# Binary vs FP32 vs INT8 Matrix Multiplication on CPUs

Does binary (1-bit) arithmetic give a practical speedup on a conventional CPU?
This repository benchmarks three matrix multiplication methods,

- **FP32**: 32-bit floating point multiply-accumulate
- **INT8**: 8-bit integers with 32-bit accumulation
- **Binary**: values in {−1, +1} packed 64 per `uint64_t`, with the dot product
  computed by XNOR and population count:
  `dot(a, b) = 2·popcount(XNOR(A, B)) − K`

Each method is implemented twice:

| Version | FP32 | INT8 | Binary |
|---|---|---|---|
| **Scalar** (plain C++) | triple loop | triple loop | XNOR + hardware `POPCNT` |
| **SIMD** (intrinsics) | AVX2 + FMA | AVX-VNNI (`vpdpbusd`) | AVX2 XOR + lookup-table popcount |

The benchmark computes `C[M×N] = A[M×K] · B[K×N]` for square outputs
`M = N ∈ {64, 128, 256}` and `K ∈ {64, 100, 250, 256, 1024}`, and reports the
execution time, speedup and packing overhead for each method. All methods are
checked to give identical outputs.

## Repository contents

| File | Description |
|---|---|
| `benchmark.cpp` | Scalar kernels, timing harness, correctness checks, CSV output |
| `simd_kernels.h` | SIMD kernels (AVX2, FMA, AVX-VNNI) and the run-time CPU check |
| `plot_results.py` | Full-width plots of every result (PNG) |
| `plot_column_figures.py` | Column-width figures used in the paper (PDF) |
| `Results/` | CSV results and plots from the paper's runs |

## Requirements

- A C++17 compiler: MSVC 2019+, GCC 9+ or Clang 10+
- An x86-64 CPU. The scalar benchmark runs on any x86-64 CPU. The SIMD
  benchmark needs **AVX2, FMA and AVX-VNNI**. If the CPU lacks them, the SIMD
  part is skipped automatically.
- Python 3 with `pandas` and `matplotlib` for the plots

## Build

**Windows (MSVC, Developer Command Prompt)**

```bat
cl /O2 /EHsc /std:c++17 benchmark.cpp
```

**Linux / macOS (GCC or Clang)**

```bash
g++ -O2 -std=c++17 benchmark.cpp -o benchmark
```

## Run

```bash
./benchmark          # 15 repetitions per measurement (default)
./benchmark 31       # custom number of repetitions (minimum 3)
```

The program prints a line per configuration and writes two files to the
current directory:

- `benchmark.csv`: scalar results
- `benchmark_simd.csv`: SIMD results, with an extra `speedup_vs_scalar` column

For stable timings, close other programs and use a
high-performance power plan. Each measurement takes one warm-up run followed by
the requested repetitions, and the **median** is reported.

## Plot

```bash
python -m pip install pandas matplotlib

# All plots, full width (PNG)
python plot_results.py benchmark.csv --simd benchmark_simd.csv

# Paper figures, one column wide (PDF): fig_time, fig_speedup, fig_packing
cd Results
python plot_column_figures.py benchmark.csv benchmark_simd.csv figures/
```

## CSV columns

| Column | Meaning |
|---|---|
| `M, N, K` | Matrix dimensions |
| `method` | `FP32`, `INT8`, `Binary_XNOR_popcount` (scalar) or `*_SIMD` |
| `kernel_ms` | Median time of the multiplication on already prepared inputs |
| `packing_ms` | Median time to pack the inputs (binary, and INT8 SIMD); 0 otherwise |
| `total_ms` | Median end-to-end time (packing + kernel), measured directly |
| `speedup_vs_fp32`, `speedup_vs_int8` | End-to-end binary speedup for that configuration |
| `fp32_int8_macs` | Multiply-accumulates, `M·N·K` |
| `binary_64bit_words` | 64-bit word operations, `M·N·⌈K/64⌉` |
| `*_var` | Sample variance of the repetitions (ms²) |
| `speedup_vs_scalar` | SIMD file only: scalar time ÷ SIMD time for the same method |

## Results summary

These are from the runs in `Results/`, single-threaded.

| | Binary vs FP32 | Binary vs INT8 |
|---|---|---|
| Scalar, kernel only | 10–29× | 13–35× |
| Scalar, end to end | 1.7–6.3× | 1.9–6.9× |
| SIMD, kernel only | 4.9–9.6× | 2.2–3.3× |
| SIMD, end to end | 2.5–8.5× | 1.15–2.9× |


## Notes and limitations

- Inputs contain only −1 and +1, so all methods give identical results. The
  benchmark measures **speed only**, not the accuracy lost by binarising real
  data.
- Binary packing converts both inputs on every run. In inference, weights can
  be packed once ahead of time, so end-to-end binary times are pessimistic.
- The smallest SIMD configurations run in a few microseconds, close to the
  timer resolution (100 ns on Windows), so their times are less precise.
