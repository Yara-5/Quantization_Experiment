#!/usr/bin/env python3
"""
Plot results from benchmark.csv produced by benchmark_final.cpp.

Usage:
    python -m pip install pandas matplotlib
    python plot_results.py benchmark.csv [--simd benchmark_simd.csv]

Outputs:
    results_execution_time.png
    results_speedup.png
    results_packing_overhead.png

If benchmark_simd.csv is given with --simd, or sits next to the main CSV,
the SIMD comparison is plotted as well:
    results_simd_execution_time.png
    results_simd_speedup.png
    results_simd_packing_overhead.png
    results_simd_vs_scalar.png
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

SIMD_METHODS = [
    ("FP32_SIMD", "FP32 (AVX2 + FMA)"),
    ("INT8_SIMD", "INT8 (AVX-VNNI, pack + kernel)"),
    ("Binary_SIMD", "Binary (AVX2, pack + kernel)"),
]


def _configuration(table):
    return table.apply(
        lambda r: f"{int(r.M)}x{int(r.N)}, K={int(r.K)}", axis=1
    )


def _by_method(df, column):
    return df.pivot_table(
        index=["M", "N", "K"], columns="method",
        values=column, aggfunc="first"
    ).reset_index()


def _grouped_bars(ax, table, series, spread=None, log=False):
    """Grouped bars, one group per configuration, one bar per series."""
    x = range(len(table))
    width = 0.8 / len(series)
    for idx, (column, label) in enumerate(series):
        offset = (idx - (len(series) - 1) / 2) * width
        kwargs = {}
        if spread is not None:
            std = spread[column]
            # Clip the lower whisker so it stays positive on a log axis.
            lower = std.clip(upper=table[column] * 0.95)
            kwargs = dict(yerr=[lower, std], capsize=2,
                          error_kw={"elinewidth": 0.8})
        ax.bar([i + offset for i in x], table[column], width, label=label,
               **kwargs)
    if log:
        ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(_configuration(table), rotation=55, ha="right")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()


def _save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_simd(csv_file, outdir):
    """Plots for benchmark_simd.csv (SIMD section of the benchmark)."""
    df = pd.read_csv(csv_file)
    required = {"M", "N", "K", "method", "packing_ms", "total_ms",
                "total_ms_var", "speedup_vs_scalar"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"{csv_file} is missing columns: {sorted(missing)}")

    total = _by_method(df, "total_ms")
    std = _by_method(df, "total_ms_var")
    for column, _ in SIMD_METHODS:
        std[column] = std[column] ** 0.5

    # SIMD execution time.
    fig, ax = plt.subplots(figsize=(12, 6))
    _grouped_bars(ax, total, SIMD_METHODS, spread=std, log=True)
    ax.set_ylabel("Median execution time (ms, log scale)\n"
                  "error bars: ±1 std = ±√variance")
    ax.set_title("SIMD matrix multiplication execution time")
    _save(fig, outdir / "results_simd_execution_time.png")

    # SIMD binary speedup against SIMD FP32 and SIMD INT8.
    speed = total[["M", "N", "K"]].copy()
    speed["vs_fp32"] = total["FP32_SIMD"] / total["Binary_SIMD"]
    speed["vs_int8"] = total["INT8_SIMD"] / total["Binary_SIMD"]
    fig, ax = plt.subplots(figsize=(12, 6))
    _grouped_bars(ax, speed, [("vs_fp32", "Binary vs FP32"),
                              ("vs_int8", "Binary vs INT8")])
    ax.axhline(1.0, linewidth=1, linestyle="--")
    ax.set_ylabel("Speedup (×), higher is better")
    ax.set_title("SIMD end-to-end binary speedup (packing included)")
    _save(fig, outdir / "results_simd_speedup.png")

    # Packing share for the two methods that pack.
    share = total[["M", "N", "K"]].copy()
    packing = _by_method(df, "packing_ms")
    for column in ("INT8_SIMD", "Binary_SIMD"):
        share[column] = 100.0 * packing[column] / total[column]
    fig, ax = plt.subplots(figsize=(12, 5))
    _grouped_bars(ax, share, [("INT8_SIMD", "INT8 (VNNI layout)"),
                              ("Binary_SIMD", "Binary (bit packing)")])
    ax.set_ylim(0, 100)
    ax.set_ylabel("Packing time / end-to-end time (%)")
    ax.set_title("Share of SIMD execution time spent packing inputs")
    _save(fig, outdir / "results_simd_packing_overhead.png")

    # SIMD vs scalar, per method.
    vs_scalar = _by_method(df, "speedup_vs_scalar")
    fig, ax = plt.subplots(figsize=(12, 6))
    _grouped_bars(ax, vs_scalar, SIMD_METHODS, log=True)
    ax.axhline(1.0, linewidth=1, linestyle="--")
    # Headroom so the one-row legend does not cover the tallest bars.
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top * 3)
    ax.legend(loc="upper center", ncol=3, fontsize="small")
    ax.set_ylabel("Scalar time / SIMD time (×, log scale)")
    ax.set_title("SIMD speedup over the scalar version of each method")
    _save(fig, outdir / "results_simd_vs_scalar.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv_file", nargs="?", default="benchmark.csv")
    parser.add_argument("--outdir", default=".")
    parser.add_argument("--simd", default=None,
                        help="SIMD results CSV (default: benchmark_simd.csv "
                             "next to the main CSV, if present)")
    args = parser.parse_args()

    df = pd.read_csv(args.csv_file)
    required = {"M", "N", "K", "method", "kernel_ms", "packing_ms", "total_ms",
                "total_ms_var"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"CSV is missing columns: {sorted(missing)}")

    # One row per method and matrix configuration.
    pivot = df.pivot_table(
        index=["M", "N", "K"], columns="method",
        values="total_ms", aggfunc="first"
    ).reset_index()
    # Spread of the repetitions: standard deviation = sqrt(sample variance).
    pivot_std = df.pivot_table(
        index=["M", "N", "K"], columns="method",
        values="total_ms_var", aggfunc="first"
    ).reset_index().pipe(
        lambda t: t.assign(**{c: t[c] ** 0.5 for c in t.columns
                              if c not in ("M", "N", "K")})
    )
    binary =df[df["method"] == "Binary_XNOR_popcount"].copy()
    binary["configuration"] = binary.apply(
        lambda r: f"{int(r.M)}x{int(r.N)}, K={int(r.K)}", axis=1
    )
    pivot["configuration"] = pivot.apply(
        lambda r: f"{int(r.M)}x{int(r.N)}, K={int(r.K)}", axis=1
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Plot 1: absolute execution times (log scale makes all configurations visible).
    fig, ax = plt.subplots(figsize=(12, 6))
    x = range(len(pivot))
    width = 0.25
    for offset, method, label in [
        (-width, "FP32", "FP32"),
        (0, "INT8", "INT8"),
        (width, "Binary_XNOR_popcount", "Binary (pack + kernel)"),
    ]:
        if method in pivot.columns:
            median = pivot[method]
            std = pivot_std[method]
            # Clip the lower whisker so it stays positive on the log axis.
            lower = std.clip(upper=median * 0.95)
            ax.bar([i + offset for i in x], median, width, label=label,
                   yerr=[lower, std], capsize=2,
                   error_kw={"elinewidth": 0.8})
    ax.set_yscale("log")
    ax.set_xticks(list(x))
    ax.set_xticklabels(pivot["configuration"], rotation=55, ha="right")
    ax.set_ylabel("Median execution time (ms, log scale)\n"
                  "error bars: ±1 std = ±√variance")
    ax.set_title("Matrix multiplication execution time")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "results_execution_time.png", dpi=200)
    plt.close(fig)

    # Plot 2: end-to-end speedup against FP32 and INT8.
    if "FP32" in pivot.columns and "INT8" in pivot.columns:
        speed = pd.DataFrame({
            "configuration": pivot["configuration"],
            "Binary vs FP32": pivot["FP32"] / pivot["Binary_XNOR_popcount"],
            "Binary vs INT8": pivot["INT8"] / pivot["Binary_XNOR_popcount"],
        })
        fig, ax = plt.subplots(figsize=(12, 6))
        x = range(len(speed))
        width = 0.36
        ax.bar([i - width/2 for i in x], speed["Binary vs FP32"],
               width, label="Binary vs FP32")
        ax.bar([i + width/2 for i in x], speed["Binary vs INT8"],
               width, label="Binary vs INT8")
        ax.axhline(1.0, linewidth=1, linestyle="--")
        ax.set_xticks(list(x))
        ax.set_xticklabels(speed["configuration"], rotation=55, ha="right")
        ax.set_ylabel("Speedup (×), higher is better")
        ax.set_title("End-to-end binary speedup (packing included)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(outdir / "results_speedup.png", dpi=200)
        plt.close(fig)

    # Plot 3: packing overhead relative to end-to-end binary time.
    binary["packing_fraction_pct"] = (
        100.0 * binary["packing_ms"] / binary["total_ms"]
    )
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(binary["configuration"], binary["packing_fraction_pct"])
    ax.set_xticks(range(len(binary)))
    ax.set_xticklabels(binary["configuration"], rotation=55, ha="right")
    ax.set_ylabel("Packing time / end-to-end time (%)")
    ax.set_title("Share of binary execution time spent packing inputs")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(outdir / "results_packing_overhead.png", dpi=200)
    plt.close(fig)

    simd_csv = (Path(args.simd) if args.simd
                else Path(args.csv_file).with_name("benchmark_simd.csv"))
    if simd_csv.exists():
        plot_simd(simd_csv, outdir)
    elif args.simd:
        raise SystemExit(f"SIMD CSV not found: {simd_csv}")

    print(f"Plots saved to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
