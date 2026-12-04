// SIMD versions of the three matrix-multiplication methods.
//
//   FP32   : AVX2 + FMA, 1 x 32 register-blocked output tile.
//   INT8   : AVX-VNNI (vpdpbusd: 4 int8 products summed per int32 lane).
//            Needs B repacked so 4 consecutive k values per column are
//            adjacent; this packing is timed like binary packing.
//   Binary : AVX2 bit packing (compare + movemask) and an AVX2 XOR +
//            nibble-lookup popcount kernel (AVX2 has no vector popcount).
//
// All kernels produce bit-exact results identical to the scalar kernels in
// benchmark.cpp. Every function here is compiled for AVX2/FMA/AVX-VNNI, so
// call them only after cpu_supports_simd_kernels() returns true.
#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
// MSVC accepts AVX intrinsics without /arch:AVX2 and emits VEX code for them.
#define SIMD_TARGET
#else
#include <cpuid.h>
#define SIMD_TARGET __attribute__((target("avx2,fma,avxvnni")))
#endif

namespace simd {

// ---------------------------------------------------------------------------
// Runtime CPU check
// ---------------------------------------------------------------------------

inline void cpuid(unsigned leaf, unsigned subleaf, unsigned regs[4]) {
#if defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) regs[i] = static_cast<unsigned>(r[i]);
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

inline std::uint64_t xgetbv0() {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    unsigned lo = 0, hi = 0;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0));
    return (static_cast<std::uint64_t>(hi) << 32) | lo;
#endif
}

// True if the CPU supports AVX2, FMA and AVX-VNNI and the OS saves YMM state.
inline bool cpu_supports_simd_kernels() {
    unsigned r[4];
    cpuid(0, 0, r);
    if (r[0] < 7) return false;

    cpuid(1, 0, r);
    const bool fma = (r[2] >> 12) & 1;
    const bool osxsave = (r[2] >> 27) & 1;
    const bool avx = (r[2] >> 28) & 1;
    if (!(fma && osxsave && avx)) return false;
    if ((xgetbv0() & 0x6) != 0x6) return false;  // XMM and YMM state enabled

    cpuid(7, 0, r);
    const bool avx2 = (r[1] >> 5) & 1;
    cpuid(7, 1, r);
    const bool avx_vnni = (r[0] >> 4) & 1;
    return avx2 && avx_vnni;
}

// Scalar popcount used only for column tails (N not a multiple of 16).
inline unsigned popcount64_tail(std::uint64_t x) {
    x -= (x >> 1) & 0x5555555555555555ULL;
    x = (x & 0x3333333333333333ULL) + ((x >> 2) & 0x3333333333333333ULL);
    x = (x + (x >> 4)) & 0x0F0F0F0F0F0F0F0FULL;
    return static_cast<unsigned>((x * 0x0101010101010101ULL) >> 56);
}

// ---------------------------------------------------------------------------
// FP32: AVX2 + FMA
// ---------------------------------------------------------------------------

// C[M,N] = A[M,K] * B[K,N]. Each output row is computed in tiles of 32
// columns held in four YMM accumulators; A[i,k] is broadcast and multiplied
// with a contiguous 32-float slice of row k of B.
SIMD_TARGET
inline void matmul_fp32(const float* A, const float* B, float* C,
                        int M, int N, int K) {
    for (int i = 0; i < M; ++i) {
        const float* a_row = A + static_cast<std::size_t>(i) * K;
        float* c_row = C + static_cast<std::size_t>(i) * N;

        int j = 0;
        for (; j + 32 <= N; j += 32) {
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const __m256 a = _mm256_set1_ps(a_row[k]);
                const float* b = B + static_cast<std::size_t>(k) * N + j;
                acc0 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b), acc0);
                acc1 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 8), acc1);
                acc2 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 16), acc2);
                acc3 = _mm256_fmadd_ps(a, _mm256_loadu_ps(b + 24), acc3);
            }
            _mm256_storeu_ps(c_row + j, acc0);
            _mm256_storeu_ps(c_row + j + 8, acc1);
            _mm256_storeu_ps(c_row + j + 16, acc2);
            _mm256_storeu_ps(c_row + j + 24, acc3);
        }
        for (; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += a_row[k] * B[static_cast<std::size_t>(k) * N + j];
            }
            c_row[j] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// INT8: AVX-VNNI
// ---------------------------------------------------------------------------

// Packed B size in bytes: ceil(K/4) groups x N columns x 4 bytes.
inline std::size_t int8_packed_size(int N, int K) {
    return static_cast<std::size_t>((K + 3) / 4) * N * 4;
}

// Repack B[K,N] for vpdpbusd: Bq[(g*N + j)*4 + t] = B[4g + t, j], with rows
// past K zero-padded. Also computes colsum[j] = sum_k B[k,j], which corrects
// for the +128 offset applied to A in the kernel (see matmul_int8).
SIMD_TARGET
inline void pack_int8(const std::int8_t* B, std::int8_t* Bq,
                      std::int32_t* colsum, int N, int K) {
    const int groups = (K + 3) / 4;
    const __m256i ones_u8 = _mm256_set1_epi8(1);

    int j = 0;
    for (; j + 32 <= N; j += 32) {
        __m256i sum0 = _mm256_setzero_si256();
        __m256i sum1 = _mm256_setzero_si256();
        __m256i sum2 = _mm256_setzero_si256();
        __m256i sum3 = _mm256_setzero_si256();

        for (int g = 0; g < groups; ++g) {
            __m256i r[4];
            for (int t = 0; t < 4; ++t) {
                const int k = 4 * g + t;
                r[t] = (k < K)
                           ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                 B + static_cast<std::size_t>(k) * N + j))
                           : _mm256_setzero_si256();
            }
            // Interleave 4 rows into 4-byte groups per column. AVX2 unpacks
            // work within 128-bit lanes, so a final cross-lane permute
            // restores column order.
            const __m256i t0 = _mm256_unpacklo_epi8(r[0], r[1]);
            const __m256i t1 = _mm256_unpackhi_epi8(r[0], r[1]);
            const __m256i t2 = _mm256_unpacklo_epi8(r[2], r[3]);
            const __m256i t3 = _mm256_unpackhi_epi8(r[2], r[3]);
            const __m256i u0 = _mm256_unpacklo_epi16(t0, t2);  // j 0-3 | 16-19
            const __m256i u1 = _mm256_unpackhi_epi16(t0, t2);  // j 4-7 | 20-23
            const __m256i u2 = _mm256_unpacklo_epi16(t1, t3);  // j 8-11 | 24-27
            const __m256i u3 = _mm256_unpackhi_epi16(t1, t3);  // j 12-15 | 28-31
            const __m256i o0 = _mm256_permute2x128_si256(u0, u1, 0x20);  // j 0-7
            const __m256i o1 = _mm256_permute2x128_si256(u2, u3, 0x20);  // j 8-15
            const __m256i o2 = _mm256_permute2x128_si256(u0, u1, 0x31);  // j 16-23
            const __m256i o3 = _mm256_permute2x128_si256(u2, u3, 0x31);  // j 24-31

            std::int8_t* dst = Bq + (static_cast<std::size_t>(g) * N + j) * 4;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), o0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 32), o1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 64), o2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 96), o3);

            // Column sums: dot each 4-byte group with (1,1,1,1).
            sum0 = _mm256_dpbusd_avx_epi32(sum0, ones_u8, o0);
            sum1 = _mm256_dpbusd_avx_epi32(sum1, ones_u8, o1);
            sum2 = _mm256_dpbusd_avx_epi32(sum2, ones_u8, o2);
            sum3 = _mm256_dpbusd_avx_epi32(sum3, ones_u8, o3);
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(colsum + j), sum0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(colsum + j + 8), sum1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(colsum + j + 16), sum2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(colsum + j + 24), sum3);
    }
    for (; j < N; ++j) {  // column tail
        std::int32_t sum = 0;
        for (int g = 0; g < groups; ++g) {
            for (int t = 0; t < 4; ++t) {
                const int k = 4 * g + t;
                const std::int8_t v =
                    (k < K) ? B[static_cast<std::size_t>(k) * N + j] : 0;
                Bq[(static_cast<std::size_t>(g) * N + j) * 4 + t] = v;
                sum += v;
            }
        }
        colsum[j] = sum;
    }
}

// Four A values starting at k, converted to unsigned by adding 128
// (x ^ 0x80), packed into one 32-bit word. Missing values (k >= K) are 0;
// they meet zero-padded B entries, so they never contribute.
inline std::int32_t a_group_u8(const std::int8_t* a_row, int k, int K) {
    std::uint32_t w = 0;
    if (k + 4 <= K) {
        std::memcpy(&w, a_row + k, 4);
        w ^= 0x80808080u;
    } else {
        for (int t = 0; k + t < K; ++t) {
            const std::uint32_t u =
                static_cast<std::uint8_t>(a_row[k + t]) ^ 0x80u;
            w |= u << (8 * t);
        }
    }
    return static_cast<std::int32_t>(w);
}

// C = A * B with A row-major int8 and B packed by pack_int8.
// vpdpbusd multiplies unsigned by signed bytes, so A is offset by +128:
//   sum_k (a+128) * b = sum_k a*b + 128 * colsum[j]
// and the 128 * colsum[j] term is subtracted at the end (exact in int32).
SIMD_TARGET
inline void matmul_int8(const std::int8_t* A, const std::int8_t* Bq,
                        const std::int32_t* colsum, std::int32_t* C,
                        int M, int N, int K) {
    const int groups = (K + 3) / 4;

    for (int i = 0; i < M; ++i) {
        const std::int8_t* a_row = A + static_cast<std::size_t>(i) * K;
        std::int32_t* c_row = C + static_cast<std::size_t>(i) * N;

        int j = 0;
        for (; j + 32 <= N; j += 32) {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            __m256i acc2 = _mm256_setzero_si256();
            __m256i acc3 = _mm256_setzero_si256();
            for (int g = 0; g < groups; ++g) {
                const __m256i a =
                    _mm256_set1_epi32(a_group_u8(a_row, 4 * g, K));
                const std::int8_t* b =
                    Bq + (static_cast<std::size_t>(g) * N + j) * 4;
                acc0 = _mm256_dpbusd_avx_epi32(
                    acc0, a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b)));
                acc1 = _mm256_dpbusd_avx_epi32(
                    acc1, a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 32)));
                acc2 = _mm256_dpbusd_avx_epi32(
                    acc2, a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 64)));
                acc3 = _mm256_dpbusd_avx_epi32(
                    acc3, a, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + 96)));
            }
            const __m256i* cs = reinterpret_cast<const __m256i*>(colsum + j);
            acc0 = _mm256_sub_epi32(acc0, _mm256_slli_epi32(_mm256_loadu_si256(cs), 7));
            acc1 = _mm256_sub_epi32(acc1, _mm256_slli_epi32(_mm256_loadu_si256(cs + 1), 7));
            acc2 = _mm256_sub_epi32(acc2, _mm256_slli_epi32(_mm256_loadu_si256(cs + 2), 7));
            acc3 = _mm256_sub_epi32(acc3, _mm256_slli_epi32(_mm256_loadu_si256(cs + 3), 7));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_row + j), acc0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_row + j + 8), acc1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_row + j + 16), acc2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_row + j + 24), acc3);
        }
        for (; j < N; ++j) {  // column tail
            std::int32_t sum = 0;
            for (int k = 0; k < K; ++k) {
                sum += static_cast<std::int32_t>(a_row[k]) *
                       Bq[(static_cast<std::size_t>(k / 4) * N + j) * 4 + k % 4];
            }
            c_row[j] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Binary: AVX2 packing + XOR / popcount kernel
// ---------------------------------------------------------------------------

// Bit k%64 of a word is 1 when the value is > 0 (i.e. +1), as in the scalar
// packer. Bits past K are 0 in both operands.
//
// packed_A[i * words + w] : row-major, 64 values of row i per word.
// packed_B[w * N + j]     : word-major, so 4 consecutive columns share one
//                           YMM register in the kernel.
SIMD_TARGET
inline void pack_binary(const std::int8_t* A, const std::int8_t* B,
                        std::uint64_t* packed_A, std::uint64_t* packed_B,
                        int M, int N, int K) {
    const int words = (K + 63) / 64;
    const __m256i zero = _mm256_setzero_si256();

    // A: 32 signs per compare + movemask.
    for (int i = 0; i < M; ++i) {
        const std::int8_t* row = A + static_cast<std::size_t>(i) * K;
        std::uint64_t* out = packed_A + static_cast<std::size_t>(i) * words;
        for (int w = 0; w < words; ++w) {
            const int k0 = 64 * w;
            std::uint64_t bits = 0;
            if (k0 + 64 <= K) {
                const __m256i lo = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(row + k0));
                const __m256i hi = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(row + k0 + 32));
                const std::uint32_t m0 = static_cast<std::uint32_t>(
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(lo, zero)));
                const std::uint32_t m1 = static_cast<std::uint32_t>(
                    _mm256_movemask_epi8(_mm256_cmpgt_epi8(hi, zero)));
                bits = (static_cast<std::uint64_t>(m1) << 32) | m0;
            } else {
                for (int t = 0; k0 + t < K; ++t) {
                    bits |= static_cast<std::uint64_t>(row[k0 + t] > 0) << t;
                }
            }
            out[w] = bits;
        }
    }

    // B: for each word, OR one bit per row into 16 columns at a time.
    for (int w = 0; w < words; ++w) {
        const int k0 = 64 * w;
        const int rows = (K - k0 < 64) ? (K - k0) : 64;
        std::uint64_t* out = packed_B + static_cast<std::size_t>(w) * N;

        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256i acc0 = zero, acc1 = zero, acc2 = zero, acc3 = zero;
            __m256i bit = _mm256_set1_epi64x(1);
            for (int t = 0; t < rows; ++t) {
                const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                    B + static_cast<std::size_t>(k0 + t) * N + j));
                const __m256i p0 = _mm256_cmpgt_epi64(_mm256_cvtepi8_epi64(v), zero);
                const __m256i p1 = _mm256_cmpgt_epi64(
                    _mm256_cvtepi8_epi64(_mm_srli_si128(v, 4)), zero);
                const __m256i p2 = _mm256_cmpgt_epi64(
                    _mm256_cvtepi8_epi64(_mm_srli_si128(v, 8)), zero);
                const __m256i p3 = _mm256_cmpgt_epi64(
                    _mm256_cvtepi8_epi64(_mm_srli_si128(v, 12)), zero);
                acc0 = _mm256_or_si256(acc0, _mm256_and_si256(p0, bit));
                acc1 = _mm256_or_si256(acc1, _mm256_and_si256(p1, bit));
                acc2 = _mm256_or_si256(acc2, _mm256_and_si256(p2, bit));
                acc3 = _mm256_or_si256(acc3, _mm256_and_si256(p3, bit));
                bit = _mm256_slli_epi64(bit, 1);
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j), acc0);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j + 4), acc1);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j + 8), acc2);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + j + 12), acc3);
        }
        for (; j < N; ++j) {  // column tail
            std::uint64_t bits = 0;
            for (int t = 0; t < rows; ++t) {
                bits |= static_cast<std::uint64_t>(
                            B[static_cast<std::size_t>(k0 + t) * N + j] > 0) << t;
            }
            out[j] = bits;
        }
    }
}

// Per-64-bit-lane popcount (Mula's nibble lookup + vpsadbw).
SIMD_TARGET
inline __m256i popcount_epi64(__m256i x) {
    const __m256i lookup = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low_mask = _mm256_set1_epi8(0x0F);
    const __m256i lo = _mm256_and_si256(x, low_mask);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), low_mask);
    const __m256i counts = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo),
                                           _mm256_shuffle_epi8(lookup, hi));
    return _mm256_sad_epu8(counts, _mm256_setzero_si256());
}

// Eight dot products from two vectors of four 64-bit mismatch counts:
// dot = K - 2 * popcount(a XOR b). Padding bits are 0 in both operands, so
// they never count as mismatches and no final-word mask is needed.
SIMD_TARGET
inline __m256i dots_from_mismatches(__m256i m_lo, __m256i m_hi, int K) {
    const __m256i even = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    const __m128i lo = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(m_lo, even));
    const __m128i hi = _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(m_hi, even));
    const __m256i m = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
    return _mm256_sub_epi32(_mm256_set1_epi32(K), _mm256_slli_epi32(m, 1));
}

SIMD_TARGET
inline void matmul_binary(const std::uint64_t* packed_A,
                          const std::uint64_t* packed_B,
                          std::int32_t* C, int M, int N, int K) {
    const int words = (K + 63) / 64;

    for (int i = 0; i < M; ++i) {
        const std::uint64_t* a_row = packed_A + static_cast<std::size_t>(i) * words;
        std::int32_t* c_row = C + static_cast<std::size_t>(i) * N;

        int j = 0;
        for (; j + 16 <= N; j += 16) {
            __m256i m0 = _mm256_setzero_si256();
            __m256i m1 = _mm256_setzero_si256();
            __m256i m2 = _mm256_setzero_si256();
            __m256i m3 = _mm256_setzero_si256();
            for (int w = 0; w < words; ++w) {
                const __m256i a =
                    _mm256_set1_epi64x(static_cast<long long>(a_row[w]));
                const __m256i* b = reinterpret_cast<const __m256i*>(
                    packed_B + static_cast<std::size_t>(w) * N + j);
                m0 = _mm256_add_epi64(m0, popcount_epi64(
                    _mm256_xor_si256(a, _mm256_loadu_si256(b))));
                m1 = _mm256_add_epi64(m1, popcount_epi64(
                    _mm256_xor_si256(a, _mm256_loadu_si256(b + 1))));
                m2 = _mm256_add_epi64(m2, popcount_epi64(
                    _mm256_xor_si256(a, _mm256_loadu_si256(b + 2))));
                m3 = _mm256_add_epi64(m3, popcount_epi64(
                    _mm256_xor_si256(a, _mm256_loadu_si256(b + 3))));
            }
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_row + j),
                                dots_from_mismatches(m0, m1, K));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(c_row + j + 8),
                                dots_from_mismatches(m2, m3, K));
        }
        for (; j < N; ++j) {  // column tail
            std::int32_t mismatches = 0;
            for (int w = 0; w < words; ++w) {
                mismatches += static_cast<std::int32_t>(popcount64_tail(
                    a_row[w] ^ packed_B[static_cast<std::size_t>(w) * N + j]));
            }
            c_row[j] = K - 2 * mismatches;
        }
    }
}

}  // namespace simd
