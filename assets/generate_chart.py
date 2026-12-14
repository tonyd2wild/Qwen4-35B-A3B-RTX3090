#!/usr/bin/env python3
"""Generate the 3-panel benchmark comparison chart for README.md."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main() -> None:
    out_path = Path(__file__).resolve().parent / "benchmark_comparison.png"

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.edgecolor": "#30363d",
        "axes.linewidth": 1.0,
    })

    bg_fig = "#0d1117"
    bg_card = "#161b22"
    grid_col = "#262c36"
    fg_main = "#e6edf3"
    fg_muted = "#9da7b3"

    fig = plt.figure(figsize=(16.5, 6.8), dpi=220, facecolor=bg_fig)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.22, 1.0, 1.12], wspace=0.20,
                          left=0.145, right=0.978, top=0.80, bottom=0.155)

    fig.suptitle(
        "Qwen4-35B-A3B on 2x RTX 3090 (240 W, Vision ON) — Configuration Comparison",
        fontsize=15.5,
        fontweight="bold",
        color=fg_main,
        y=0.955,
    )
    fig.text(
        0.5,
        0.902,
        "Stock W4A16-FP8PLE vs W8A16-Dense + DFlash2 Tuning (Dec 2026)",
        ha="center",
        va="center",
        fontsize=11.5,
        color=fg_muted,
    )

    configs = [
        "Stock MTP=1\n(BF16 KV)",
        "Stock DFlash2\n(FP8 KV, util=0.94)",
        "W8-Dense\n(BF16 KV, Peak)",
        "W8-Dense + FP8 KV\n(seqs=16, util=0.97)",
        "W8-Dense + FP8 KV\n(seqs=8, util=0.97) ★",
    ]
    y = np.arange(len(configs))

    # --- Panel 1: Decode Throughput (tok/s) ---
    ax1 = fig.add_subplot(gs[0, 0], facecolor=bg_card)
    code_1u = [187.1, 329.1, 378.9, 341.6, 353.8]
    code_4u = [572.0, 742.1, 875.0, 850.1, 795.7]
    h = 0.34

    bars_4u = ax1.barh(y + h / 2, code_4u, height=h, color="#34d399", label="4-Stream Code (total)")
    bars_1u = ax1.barh(y - h / 2, code_1u, height=h, color="#38bdf8", label="1-Stream Code (sampled)")

    for bar, val in zip(bars_4u, code_4u):
        ax1.text(val + 14, bar.get_y() + bar.get_height() / 2, f"{val:.0f}",
                 va="center", ha="left", color="#a7f3d0", fontsize=9.5, fontweight="bold")
    for bar, val in zip(bars_1u, code_1u):
        ax1.text(val + 14, bar.get_y() + bar.get_height() / 2, f"{val:.0f}",
                 va="center", ha="left", color="#bae6fd", fontsize=9.5, fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(configs, color=fg_main, fontsize=10, fontweight="normal")
    ax1.get_yticklabels()[-1].set_color("#fcd34d")
    ax1.get_yticklabels()[-1].set_fontweight("bold")
    ax1.set_xlim(0, 1020)
    ax1.set_ylim(-0.6, len(configs) - 0.35)
    ax1.set_xlabel("Throughput (tok/s)  —  higher is better", color=fg_muted, fontsize=10, labelpad=8)
    ax1.set_title("1. Decode Throughput (Code)", color=fg_main, fontsize=12, fontweight="bold", pad=12)
    ax1.grid(axis="x", color=grid_col, linestyle="--", linewidth=0.8)
    ax1.set_axisbelow(True)
    ax1.tick_params(axis="x", colors=fg_muted)
    ax1.tick_params(axis="y", length=0, pad=8)
    leg = ax1.legend(loc="lower right", frameon=True, facecolor=bg_fig, edgecolor="#30363d",
                     fontsize=9, labelcolor=fg_main)
    for txt in leg.get_texts():
        txt.set_color(fg_main)

    # --- Panel 2: KV Cache Pool (K tokens) ---
    ax2 = fig.add_subplot(gs[0, 1], facecolor=bg_card)
    kv_k = [386.1, 736.0, 520.5, 843.4, 910.2]
    kv_mult = [v / 262.144 for v in kv_k]
    kv_colors = ["#6366f1", "#6366f1", "#6366f1", "#818cf8", "#f59e0b"]

    bars_kv = ax2.barh(y, kv_k, height=0.52, color=kv_colors)
    for i, (bar, val, mult) in enumerate(zip(bars_kv, kv_k, kv_mult)):
        label_col = "#fde68a" if i == len(kv_k) - 1 else "#e0e7ff"
        fw = "bold" if i >= 3 else "normal"
        ax2.text(val + 16, bar.get_y() + bar.get_height() / 2, f"{val:.0f}K ({mult:.2f}x)",
                 va="center", ha="left", color=label_col, fontsize=9.8, fontweight=fw)

    ax2.axvline(262.144, color="#6e7681", linestyle=":", linewidth=1.2)
    ax2.text(276, -0.49, "1x @ 262K", color=fg_muted, fontsize=8.5, va="bottom")

    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0, 1340)
    ax2.set_ylim(-0.6, len(configs) - 0.35)
    ax2.set_xlabel("KV Pool (K tokens @ 262K ctx)  —  higher is better", color=fg_muted, fontsize=10, labelpad=8)
    ax2.set_title("2. KV Cache Capacity", color=fg_main, fontsize=12, fontweight="bold", pad=12)
    ax2.grid(axis="x", color=grid_col, linestyle="--", linewidth=0.8)
    ax2.set_axisbelow(True)
    ax2.tick_params(axis="x", colors=fg_muted)
    ax2.tick_params(axis="y", length=0)

    # --- Panel 3: Real Multi-Agent Batch Time (seconds, lower is better) ---
    ax3 = fig.add_subplot(gs[0, 2], facecolor=bg_card)
    batch_labels = [
        "W8-Dense\nBF16 KV\n(521K, evictions)",
        "Stock DFlash2\nFP8 KV\n(736K, ~55% hits)",
        "W8-Dense ★\nFP8 KV\n(843K, ~85% hits)",
    ]
    yb = np.arange(len(batch_labels))
    mids = [393.0, 231.0, 98.0]
    mins = [369.0, 220.0, 95.0]
    maxs = [417.0, 242.0, 101.0]
    errs = [[m - lo for m, lo in zip(mids, mins)], [hi - m for m, hi in zip(mids, maxs)]]
    bcols = ["#f87171", "#60a5fa", "#22c55e"]

    bars_b = ax3.bar(yb, mids, width=0.50, color=bcols, yerr=errs,
                     error_kw={"ecolor": "#e6edf3", "elinewidth": 1.6, "capsize": 6, "capthick": 1.4})

    texts = [
        ("369–417 s", "#fecaca"),
        ("220–242 s", "#bfdbfe"),
        ("95–101 s\n(2.3x faster!)", "#bbf7d0"),
    ]
    for bar, hi, (lbl, col) in zip(bars_b, maxs, texts):
        ax3.text(bar.get_x() + bar.get_width() / 2, hi + 14, lbl,
                 ha="center", va="bottom", color=col, fontsize=10, fontweight="bold")

    ax3.set_xticks(yb)
    ax3.set_xticklabels(batch_labels, color=fg_main, fontsize=9.0, linespacing=1.25)
    ax3.get_xticklabels()[-1].set_color("#86efac")
    ax3.get_xticklabels()[-1].set_fontweight("bold")
    ax3.set_xlim(-0.55, 2.55)
    ax3.set_ylim(0, 540)
    ax3.set_ylabel("Wall Time (seconds)  —  lower is better", color=fg_muted, fontsize=10, labelpad=6)
    ax3.set_title("3. Real Multi-Agent Batch Time", color=fg_main, fontsize=12, fontweight="bold", pad=12)
    ax3.grid(axis="y", color=grid_col, linestyle="--", linewidth=0.8)
    ax3.set_axisbelow(True)
    ax3.tick_params(axis="y", colors=fg_muted)
    ax3.tick_params(axis="x", length=0, pad=8)

    ax3.text(
        0.5,
        0.955,
        "seqs=8 boosts KV further: 843K → 910K (+67K)",
        transform=ax3.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#fde68a",
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#1f242d", "edgecolor": "#f59e0b", "linewidth": 0.9},
    )

    for ax in (ax1, ax2, ax3):
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.025,
        "★ Recommended: MODEL_DIR=~/models/Qwen4-35B-A3B-W8Dense P2P=1 KV=fp8 UTIL=0.97 MAX_SEQS=8 ./launch/launch_tp2_dflash2.sh",
        ha="center",
        va="center",
        fontsize=9.5,
        color=fg_muted,
        family="DejaVu Sans Mono",
    )

    fig.savefig(out_path, dpi=220, facecolor=bg_fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
