#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include "simd_kernels.h"

using Clock = std::chrono::steady_clock;

// Portable 64-bit population count.
// MSVC uses its 64-bit intrinsic; GCC/Clang use the compiler builtin.
static inline unsigned int popcount64(std::uint64_t x) {
#if defined(_MSC_VER) && defined(_M_X64)
    return static_cast<unsigned int>(__popcnt64(x));
#elif defined(__GNUC__) || defined(__clang__)
    return static_cast<unsigned int>(__builtin_popcountll(x));
#else
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) +
        ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<unsigned int>(
        (x * 0x0101010101010101ULL) >> 56);
#endif
}

struct Timing {
    double kernel_ms = 0.0;
    double packing_ms = 0.0;
    double total_ms = 0.0;
    // Sample variance (n - 1) of the repetitions, in ms^2.
    double kernel_var = 0.0;
    double packing_var = 0.0;
    double total_var = 0.0;
};

struct Result {
    int M, N, K;
    Timing fp32, int8, binary;
    double speedup_binary_vs_fp32;
    double speedup_binary_vs_int8;
    std::uint64_t mac_count;
    std::uint64_t binary_word_count;
};

static volatile std::int64_t g_sink = 0;

// Conventional FP32 matrix multiplication: C[M,N] = A[M,K] * B[K,N].
// The inputs in this experiment contain only -1 and +1, so results are exact
// integers for the tested K values.
void matmul_fp32(const std::vector<float>& A,
                 const std::vector<float>& B,
                 std::vector<float>& C,
                 int M, int N, int K) {
    std::fill(C.begin(), C.end(), 0.0f);
    // Index through local restrict pointers rather than the vectors: MSVC
    // otherwise reloads the vectors' data pointers on every inner iteration
    // (it cannot rule out aliasing, especially with int8_t, a char type).
    const float* __restrict Ap = A.data();
    const float* __restrict Bp = B.data();
    float* __restrict Cp = C.data();

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            const float a = Ap[static_cast<std::size_t>(i) * K + k];
            const std::size_t b_row = static_cast<std::size_t>(k) * N;
            const std::size_t c_row = static_cast<std::size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                Cp[c_row + j] += a * Bp[b_row + j];
            }
        }
    }
}

// INT8 matrix multiplication with INT32 accumulation.
void matmul_int8(const std::vector<std::int8_t>& A,
                 const std::vector<std::int8_t>& B,
                 std::vector<std::int32_t>& C,
                 int M, int N, int K) {
    std::fill(C.begin(), C.end(), 0);
    // Index through local restrict pointers rather than the vectors: MSVC
    // otherwise reloads the vectors' data pointers on every inner iteration
    // (it cannot rule out aliasing, especially with int8_t, a char type).
    const std::int8_t* __restrict Ap = A.data();
    const std::int8_t* __restrict Bp = B.data();
    std::int32_t* __restrict Cp = C.data();

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            const std::int32_t a =
                static_cast<std::int32_t>(Ap[static_cast<std::size_t>(i) * K + k]);
            const std::size_t b_row = static_cast<std::size_t>(k) * N;
            const std::size_t c_row = static_cast<std::size_t>(i) * N;
            for (int j = 0; j < N; ++j) {
                Cp[c_row + j] += a * static_cast<std::int32_t>(Bp[b_row + j]);
            }
        }
    }
}

// Pack A by rows: packed_A[m * words + w] stores 64 values from row m.
// Pack B by columns: packed_B[j * words + w] stores 64 values from column j.
// Bit 1 represents +1; bit 0 represents -1.
void pack_binary_matrices(const std::vector<std::int8_t>& A,
                          const std::vector<std::int8_t>& B,
                          std::vector<std::uint64_t>& packed_A,
                          std::vector<std::uint64_t>& packed_B,
                          int M, int N, int K) {
    const int words = (K + 63) / 64;
    std::fill(packed_A.begin(), packed_A.end(), 0ULL);
    std::fill(packed_B.begin(), packed_B.end(), 0ULL);

    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            if (A[static_cast<std::size_t>(i) * K + k] > 0) {
                packed_A[static_cast<std::size_t>(i) * words + (k / 64)] |=
                    (1ULL << (k % 64));
            }
        }
    }

    for (int j = 0; j < N; ++j) {
        for (int k = 0; k < K; ++k) {
            if (B[static_cast<std::size_t>(k) * N + j] > 0) {
                packed_B[static_cast<std::size_t>(j) * words + (k / 64)] |=
                    (1ULL << (k % 64));
            }
        }
    }
}

// Binary dot product:
// dot(a,b) = 2 * popcount(XNOR(a,b)) - K.
// The final-word mask also makes this correct when K is not divisible by 64.
void matmul_binary_xnor_popcount(const std::vector<std::uint64_t>& packed_A,
                                 const std::vector<std::uint64_t>& packed_B,
                                 std::vector<std::int32_t>& C,
                                 int M, int N, int K) {
    const int words = (K + 63) / 64;
    std::fill(C.begin(), C.end(), 0);

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            std::int32_t matches = 0;

            for (int w = 0; w < words; ++w) {
                const int bits_in_word = std::min(64, K - 64 * w);
                const std::uint64_t mask =
                    (bits_in_word == 64)
                        ? ~0ULL
                        : ((1ULL << bits_in_word) - 1ULL);

                const std::uint64_t a =
                    packed_A[static_cast<std::size_t>(i) * words + w];
                const std::uint64_t b =
                    packed_B[static_cast<std::size_t>(j) * words + w];

                const std::uint64_t equal_bits = ~(a ^ b) & mask;
                matches += static_cast<std::int32_t>(
                    popcount64(equal_bits));
            }

            C[static_cast<std::size_t>(i) * N + j] = 2 * matches - K;
        }
    }
}

// Returns the median time in ms. If variance_ms2 is given, it also receives
// the sample variance (n - 1 in the denominator) of the timed repetitions.
template <typename Function>
double median_time_ms(Function function, int repetitions,
                      double* variance_ms2 = nullptr) {
    std::vector<double> samples;
    samples.reserve(repetitions);

    function(); // warm-up

    for (int r = 0; r < repetitions; ++r) {
        const auto start = Clock::now();
        function();
        const auto stop = Clock::now();

        const double ms =
            std::chrono::duration<double, std::milli>(stop - start).count();
        samples.push_back(ms);
    }

    if (variance_ms2 != nullptr) {
        const double n = static_cast<double>(samples.size());
        const double mean =
            std::accumulate(samples.begin(), samples.end(), 0.0) / n;
        double squared = 0.0;
        for (double x : samples) squared += (x - mean) * (x - mean);
        *variance_ms2 = (samples.size() > 1) ? squared / (n - 1.0) : 0.0;
    }

    std::sort(samples.begin(), samples.end());
    if (samples.size() % 2 == 1) {
        return samples[samples.size() / 2];
    }
    return 0.5 * (samples[samples.size() / 2 - 1] +
                  samples[samples.size() / 2]);
}

std::int64_t checksum(const std::vector<float>& values) {
    long double sum = 0.0;
    for (float x : values) sum += x;
    return static_cast<std::int64_t>(sum);
}

std::int64_t checksum(const std::vector<std::int32_t>& values) {
    return std::accumulate(values.begin(), values.end(), std::int64_t{0});
}

bool outputs_match(const std::vector<float>& fp,
                   const std::vector<std::int32_t>& integer,
                   const std::vector<std::int32_t>& binary) {
    if (fp.size() != integer.size() || fp.size() != binary.size()) return false;

    for (std::size_t i = 0; i < fp.size(); ++i) {
        const auto fp_rounded = static_cast<std::int32_t>(fp[i]);
        if (fp_rounded != integer[i] || integer[i] != binary[i]) {
            return false;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------
// SIMD comparison. Runs after the scalar benchmark on the same matrices
// (regenerated from the same seed in the same order) and writes
// benchmark_simd.csv: the scalar CSV's columns plus speedup_vs_scalar, the
// scalar total time of the same method divided by its SIMD total time.
// ---------------------------------------------------------------------------
int run_simd_benchmark(int repetitions,
                       const std::vector<int>& output_sizes,
                       const std::vector<int>& channel_counts,
                       const std::vector<Result>& scalar_results) {
    std::cout << "\n\nSIMD comparison: FP32 AVX2+FMA, INT8 AVX-VNNI, "
                 "binary AVX2\n";
    if (!simd::cpu_supports_simd_kernels()) {
        std::cout << "Skipped: this CPU or OS does not support AVX2, FMA and "
                     "AVX-VNNI.\n";
        return 0;
    }
    std::cout << "Same input matrices and repetitions as the scalar run.\n\n";

    const std::string output_path = "benchmark_simd.csv";
    std::ofstream csv(output_path);
    if (!csv) {
        std::cerr << "Error: could not create " << output_path << '\n';
        return 1;
    }
    csv << "M,N,K,method,kernel_ms,packing_ms,total_ms,"
           "speedup_vs_fp32,speedup_vs_int8,fp32_int8_macs,binary_64bit_words,"
           "kernel_ms_var,packing_ms_var,total_ms_var,speedup_vs_scalar\n";
    csv << std::fixed << std::setprecision(6);

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> bit(0, 1);
    std::size_t config_index = 0;

    for (int size : output_sizes) {
        for (int K : channel_counts) {
            const int M = size;
            const int N = size;
            const std::size_t a_size = static_cast<std::size_t>(M) * K;
            const std::size_t b_size = static_cast<std::size_t>(K) * N;
            const std::size_t c_size = static_cast<std::size_t>(M) * N;

            // Same generation order as the scalar run -> same matrices.
            std::vector<float> A_fp(a_size), B_fp(b_size);
            std::vector<std::int8_t> A_i8(a_size), B_i8(b_size);
            for (std::size_t i = 0; i < a_size; ++i) {
                const std::int8_t value = bit(rng) ? 1 : -1;
                A_i8[i] = value;
                A_fp[i] = static_cast<float>(value);
            }
            for (std::size_t i = 0; i < b_size; ++i) {
                const std::int8_t value = bit(rng) ? 1 : -1;
                B_i8[i] = value;
                B_fp[i] = static_cast<float>(value);
            }

            // Untimed scalar reference for the correctness check.
            std::vector<std::int32_t> C_ref(c_size);
            matmul_int8(A_i8, B_i8, C_ref, M, N, K);

            std::vector<float> C_fp(c_size);
            std::vector<std::int32_t> C_i8(c_size), C_bin(c_size);
            Timing t_fp, t_i8, t_bin;

            // FP32: no packing.
            t_fp.kernel_ms = median_time_ms(
                [&] {
                    simd::matmul_fp32(A_fp.data(), B_fp.data(), C_fp.data(),
                                      M, N, K);
                },
                repetitions, &t_fp.kernel_var);
            t_fp.total_ms = t_fp.kernel_ms;
            t_fp.total_var = t_fp.kernel_var;
            g_sink += checksum(C_fp);

            // INT8: pack B into VNNI layout (+ column sums), then kernel.
            std::vector<std::int8_t> B_q(simd::int8_packed_size(N, K));
            std::vector<std::int32_t> colsum(N);
            auto pack_i8 = [&] {
                simd::pack_int8(B_i8.data(), B_q.data(), colsum.data(), N, K);
            };
            auto kernel_i8 = [&] {
                simd::matmul_int8(A_i8.data(), B_q.data(), colsum.data(),
                                  C_i8.data(), M, N, K);
            };
            t_i8.packing_ms =
                median_time_ms(pack_i8, repetitions, &t_i8.packing_var);
            t_i8.kernel_ms =
                median_time_ms(kernel_i8, repetitions, &t_i8.kernel_var);
            t_i8.total_ms = median_time_ms(
                [&] { pack_i8(); kernel_i8(); },
                repetitions, &t_i8.total_var);
            g_sink += checksum(C_i8);

            // Binary: pack signs into bits, then XOR + popcount kernel.
            const int words = (K + 63) / 64;
            std::vector<std::uint64_t> packed_A(
                static_cast<std::size_t>(M) * words);
            std::vector<std::uint64_t> packed_B(
                static_cast<std::size_t>(words) * N);
            auto pack_bin = [&] {
                simd::pack_binary(A_i8.data(), B_i8.data(), packed_A.data(),
                                  packed_B.data(), M, N, K);
            };
            auto kernel_bin = [&] {
                simd::matmul_binary(packed_A.data(), packed_B.data(),
                                    C_bin.data(), M, N, K);
            };
            t_bin.packing_ms =
                median_time_ms(pack_bin, repetitions, &t_bin.packing_var);
            t_bin.kernel_ms =
                median_time_ms(kernel_bin, repetitions, &t_bin.kernel_var);
            t_bin.total_ms = median_time_ms(
                [&] { pack_bin(); kernel_bin(); },
                repetitions, &t_bin.total_var);
            g_sink += checksum(C_bin);

            if (!outputs_match(C_fp, C_i8, C_bin) || C_i8 != C_ref) {
                std::cerr << "ERROR: SIMD output mismatch for M=N=" << size
                          << ", K=" << K << '\n';
                return 2;
            }

            const Result& scalar = scalar_results[config_index++];
            auto ratio = [](double num, double den) {
                return (den > 0.0) ? num / den : 0.0;
            };
            const double speedup_vs_fp32 = ratio(t_fp.total_ms, t_bin.total_ms);
            const double speedup_vs_int8 = ratio(t_i8.total_ms, t_bin.total_ms);
            const double fp_vs_scalar = ratio(scalar.fp32.total_ms, t_fp.total_ms);
            const double i8_vs_scalar = ratio(scalar.int8.total_ms, t_i8.total_ms);
            const double bin_vs_scalar =
                ratio(scalar.binary.total_ms, t_bin.total_ms);

            std::cout << "M=N=" << std::setw(3) << size
                      << ", K=" << std::setw(4) << K
                      << " | FP32 " << std::setw(9) << t_fp.total_ms << " ms"
                      << " | INT8 pack+kernel " << std::setw(9)
                      << t_i8.total_ms << " ms"
                      << " | Binary pack+kernel " << std::setw(9)
                      << t_bin.total_ms << " ms"
                      << std::setprecision(2)
                      << " | binary vs FP32 " << speedup_vs_fp32 << "x"
                      << " | vs scalar: FP32 " << fp_vs_scalar
                      << "x, INT8 " << i8_vs_scalar
                      << "x, binary " << bin_vs_scalar << "x"
                      << std::setprecision(6) << '\n';

            auto write_row = [&](const char* method, const Timing& timing,
                                 double vs_scalar) {
                csv << M << ',' << N << ',' << K << ',' << method << ','
                    << timing.kernel_ms << ',' << timing.packing_ms << ','
                    << timing.total_ms << ','
                    << speedup_vs_fp32 << ',' << speedup_vs_int8 << ','
                    << static_cast<std::uint64_t>(M) * N * K << ','
                    << static_cast<std::uint64_t>(M) * N * words << ','
                    << std::scientific << timing.kernel_var << ','
                    << timing.packing_var << ',' << timing.total_var
                    << std::fixed << ',' << vs_scalar << '\n';
            };
            write_row("FP32_SIMD", t_fp, fp_vs_scalar);
            write_row("INT8_SIMD", t_i8, i8_vs_scalar);
            write_row("Binary_SIMD", t_bin, bin_vs_scalar);
        }
    }

    csv.close();
    std::cout << "\nAll SIMD correctness checks passed (bit-exact vs scalar).\n";
    std::cout << "Results written to: " << output_path << '\n';
    std::cout << "INT8 and binary SIMD total_ms include packing; INT8 packing "
                 "reorders B for vpdpbusd.\n";
    return 0;
}

int main(int argc, char* argv[]) {
    int repetitions = 15;
    if (argc >= 2) {
        repetitions = std::max(3, std::atoi(argv[1]));
    }

    // Square output matrices with several inner dimensions.
    // K=100 and K=250 exercise partial final 64-bit words.
    const std::vector<int> output_sizes = {64, 128, 256};
    const std::vector<int> channel_counts = {64, 100, 250, 256, 1024};

    const std::string output_path = "benchmark.csv";
    std::ofstream csv(output_path);
    if (!csv) {
        std::cerr << "Error: could not create " << output_path << '\n';
        return 1;
    }

    csv << "M,N,K,method,kernel_ms,packing_ms,total_ms,"
           "speedup_vs_fp32,speedup_vs_int8,fp32_int8_macs,binary_64bit_words,"
           "kernel_ms_var,packing_ms_var,total_ms_var\n";
    csv << std::fixed << std::setprecision(6);

    std::vector<Result> results;
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> bit(0, 1);

    std::cout << "Binary XNOR-popcount matrix multiplication benchmark\n";
    std::cout << "Repetitions per measurement: " << repetitions << "\n\n";

    for (int size : output_sizes) {
        for (int K : channel_counts) {
            const int M = size;
            const int N = size;
            const std::size_t a_size = static_cast<std::size_t>(M) * K;
            const std::size_t b_size = static_cast<std::size_t>(K) * N;
            const std::size_t c_size = static_cast<std::size_t>(M) * N;

            std::vector<float> A_fp(a_size), B_fp(b_size);
            std::vector<std::int8_t> A_i8(a_size), B_i8(b_size);

            // Generate one set of {-1,+1} values and reuse it for all methods.
            for (std::size_t i = 0; i < a_size; ++i) {
                const std::int8_t value = bit(rng) ? 1 : -1;
                A_i8[i] = value;
                A_fp[i] = static_cast<float>(value);
            }
            for (std::size_t i = 0; i < b_size; ++i) {
                const std::int8_t value = bit(rng) ? 1 : -1;
                B_i8[i] = value;
                B_fp[i] = static_cast<float>(value);
            }

            std::vector<float> C_fp(c_size);
            std::vector<std::int32_t> C_i8(c_size), C_bin(c_size);

            Timing t_fp, t_i8, t_bin;

            t_fp.kernel_ms = median_time_ms(
                [&] { matmul_fp32(A_fp, B_fp, C_fp, M, N, K); },
                repetitions, &t_fp.kernel_var);
            t_fp.total_ms = t_fp.kernel_ms;
            t_fp.total_var = t_fp.kernel_var;
            g_sink += checksum(C_fp);

            t_i8.kernel_ms = median_time_ms(
                [&] { matmul_int8(A_i8, B_i8, C_i8, M, N, K); },
                repetitions, &t_i8.kernel_var);
            t_i8.total_ms = t_i8.kernel_ms;
            t_i8.total_var = t_i8.kernel_var;
            g_sink += checksum(C_i8);

            const int words = (K + 63) / 64;
            std::vector<std::uint64_t> packed_A(
                static_cast<std::size_t>(M) * words);
            std::vector<std::uint64_t> packed_B(
                static_cast<std::size_t>(N) * words);

            t_bin.packing_ms = median_time_ms(
                [&] {
                    pack_binary_matrices(A_i8, B_i8, packed_A, packed_B,
                                         M, N, K);
                },
                repetitions, &t_bin.packing_var);

            t_bin.kernel_ms = median_time_ms(
                [&] {
                    matmul_binary_xnor_popcount(
                        packed_A, packed_B, C_bin, M, N, K);
                },
                repetitions, &t_bin.kernel_var);
            // Measure end-to-end time directly. This is more accurate than
            // adding two independently measured medians.
            t_bin.total_ms = median_time_ms(
                [&] {
                    pack_binary_matrices(A_i8, B_i8, packed_A, packed_B,
                                         M, N, K);
                    matmul_binary_xnor_popcount(
                        packed_A, packed_B, C_bin, M, N, K);
                },
                repetitions, &t_bin.total_var);
            g_sink += checksum(C_bin);

            if (!outputs_match(C_fp, C_i8, C_bin)) {
                std::cerr << "ERROR: output mismatch for M=N=" << size
                          << ", K=" << K << '\n';
                return 2;
            }

            Result result{};
            result.M = M;
            result.N = N;
            result.K = K;
            result.fp32 = t_fp;
            result.int8 = t_i8;
            result.binary = t_bin;
            result.speedup_binary_vs_fp32 =
                (t_bin.total_ms > 0.0) ? t_fp.total_ms / t_bin.total_ms : 0.0;
            result.speedup_binary_vs_int8 =
                (t_bin.total_ms > 0.0) ? t_i8.total_ms / t_bin.total_ms : 0.0;
            result.mac_count =
                static_cast<std::uint64_t>(M) * N * K;
            result.binary_word_count =
                static_cast<std::uint64_t>(M) * N * words;
            results.push_back(result);

            std::cout << "M=N=" << std::setw(3) << size
                      << ", K=" << std::setw(4) << K
                      << " | FP32 " << std::setw(9) << t_fp.total_ms << " ms"
                      << " | INT8 " << std::setw(9) << t_i8.total_ms << " ms"
                      << " | Binary kernel " << std::setw(9) << t_bin.kernel_ms
                      << " ms"
                      << " | pack+kernel " << std::setw(9) << t_bin.total_ms
                      << " ms"
                      << " | speedup vs FP32 "
                      << std::setprecision(2)
                      << result.speedup_binary_vs_fp32 << "x"
                      << std::setprecision(6) << '\n';

            auto write_row = [&](const char* method, const Timing& timing) {
                csv << M << ',' << N << ',' << K << ',' << method << ','
                    << timing.kernel_ms << ',' << timing.packing_ms << ','
                    << timing.total_ms << ','
                    << result.speedup_binary_vs_fp32 << ','
                    << result.speedup_binary_vs_int8 << ','
                    << result.mac_count << ','
                    << result.binary_word_count << ','
                    << std::scientific << timing.kernel_var << ','
                    << timing.packing_var << ',' << timing.total_var
                    << std::fixed << '\n';
            };

            write_row("FP32", t_fp);
            write_row("INT8", t_i8);
            write_row("Binary_XNOR_popcount", t_bin);
        }
    }

    csv.close();

    std::cout << "\nAll correctness checks passed.\n";
    std::cout << "Results written to: " << output_path << '\n';
    std::cout << "Checksum guard: " << g_sink << '\n';
    std::cout << "\nNote: binary total_ms is measured directly and includes packing + kernel.\n";
    std::cout << "FP32 and INT8 here are simple single-threaded C++ baselines,\n";
    std::cout << "not vendor-optimized BLAS / SIMD library implementations.\n";

    return run_simd_benchmark(repetitions, output_sizes, channel_counts,
                              results);
}
