#!/usr/bin/env python3
"""Column-width figures for a two-column paper.

Usage:
    python plot_column_figures.py benchmark.csv benchmark_simd.csv [outdir]

Writes fig_time.pdf, fig_speedup.pdf, fig_packing.pdf. Each figure is one
column wide (3.4 in) with the scalar panel on top and the SIMD panel below.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COL_W = 3.4  # inches, typical IEEE/ACM column width
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e3e3e3"

plt.rcParams.update({
    "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
    "xtick.labelsize": 5.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def pivot(df, col):
    return df.pivot_table(index=["M", "K"], columns="method",
                          values=col, aggfunc="first").sort_index()


def x_axis(ax, index, show_labels):
    """K values as tick labels, M=N groups marked with separators below."""
    ks = [k for _, k in index]
    ms = [m for m, _ in index]
    x = np.arange(len(index))
    ax.set_xticks(x)
    ax.set_xticklabels(ks if show_labels else [])
    ax.set_xlim(-0.6, len(index) - 0.4)
    ax.tick_params(axis="x", length=0, pad=2)
    for i in range(1, len(index)):
        if ms[i] != ms[i - 1]:
            ax.axvline(i - 0.5, color=GRID, lw=0.8, zorder=0)
    if show_labels:
        for m in sorted(set(ms)):
            idx = [i for i, v in enumerate(ms) if v == m]
            ax.text(np.mean(idx), -0.17, f"M=N={m}", transform=ax.get_xaxis_transform(),
                    ha="center", va="top", fontsize=6.5, color=INK)
        ax.text(-0.02, -0.06, "K", transform=ax.transAxes, ha="right",
                va="top", fontsize=6, color=MUTED)
    return x


def bars(ax, x, series, log=False):
    n = len(series)
    w = 0.8 / n
    for i, (vals, err, color, label) in enumerate(series):
        off = (i - (n - 1) / 2) * w
        kw = {}
        if err is not None:
            lower = np.minimum(err, vals * 0.9)
            kw = dict(yerr=[lower, err], capsize=0,
                      error_kw=dict(elinewidth=0.5, ecolor=INK))
        ax.bar(x + off, vals, w * 0.88, color=color, label=label, zorder=2, **kw)
    if log:
        ax.set_yscale("log")
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def two_panel(height):
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, height), sharex=False)
    return fig, axes


def finish(fig, axes, path, ylabel):
    for ax, title in zip(axes, ("(a) Scalar", "(b) SIMD")):
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.0,
               columnspacing=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def main():
    scalar = pd.read_csv(sys.argv[1])
    simd = pd.read_csv(sys.argv[2])
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else Path(".")
    out.mkdir(parents=True, exist_ok=True)

    names = [
        (scalar, ("FP32", "INT8", "Binary_XNOR_popcount")),
        (simd, ("FP32_SIMD", "INT8_SIMD", "Binary_SIMD")),
    ]
    labels = ("FP32", "INT8", "Binary")
    colors = (BLUE, ORANGE, AQUA)

    # 1. Execution time (end to end), log scale, +/- 1 SD.
    fig, axes = two_panel(3.3)
    for row, (ax, (df, methods)) in enumerate(zip(axes, names)):
        t, sd = pivot(df, "total_ms"), pivot(df, "total_ms_var") ** 0.5
        x = x_axis(ax, t.index, show_labels=(row == 1))
        bars(ax, x, [(t[m].values, sd[m].values, c, l)
                     for m, c, l in zip(methods, colors, labels)], log=True)
    finish(fig, axes, out / "fig_time.pdf", "Time (ms, log)")

    # 2. End-to-end binary speedup.
    fig, axes = two_panel(3.1)
    for row, (ax, (df, methods)) in enumerate(zip(axes, names)):
        t = pivot(df, "total_ms")
        fp, i8, b = (t[m].values for m in methods)
        x = x_axis(ax, t.index, show_labels=(row == 1))
        bars(ax, x, [(fp / b, None, BLUE, "Binary vs FP32"),
                     (i8 / b, None, ORANGE, "Binary vs INT8")])
        ax.axhline(1, color=INK, lw=0.6, zorder=3)
    finish(fig, axes, out / "fig_speedup.pdf", "Speedup (×)")

    # 3. Packing share of end-to-end time.
    fig, axes = two_panel(3.1)
    for row, (ax, (df, methods)) in enumerate(zip(axes, names)):
        t, p = pivot(df, "total_ms"), pivot(df, "packing_ms")
        x = x_axis(ax, t.index, show_labels=(row == 1))
        series = [(100 * p[methods[2]].values / t[methods[2]].values, None,
                   AQUA, "Binary")]
        if row == 1:
            series.insert(0, (100 * p[methods[1]].values / t[methods[1]].values,
                              None, ORANGE, "INT8"))
        bars(ax, x, series)
        ax.set_ylim(0, 100)
    # legend from SIMD panel (has both series)
    for ax, title in zip(axes, ("(a) Scalar", "(b) SIMD")):
        ax.set_title(title, loc="left", pad=3)
        ax.set_ylabel("Packing share (%)")
    h, l = axes[1].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.6)
    fig.savefig(out / "fig_packing.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
