"""Generate crisp vector PDF figures for the standalone OFH vs. Creative Priming technical report."""
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

OUT = Path(__file__).resolve().parent

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.0,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

BLUE = "#1F5A96"
TEAL = "#1B8A7D"
AMBER = "#C46D1B"
SLATE = "#5C6B7A"
RED = "#B53A3A"
LIGHT_BG = "#F5F8FB"


def make_fig1_scores_and_pairwise():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.1), gridspec_kw={"width_ratios": [1.05, 1.25]})

    # Panel A: Grouped bar chart of Top-2 Tournament quality profile on Qwen4-35B-A3B (N, U, F, P)
    metrics = ["Novelty\n(N)", "Utility\n(U)", "Feasibility\n(F)", "Parsimony\n(P)"]
    x = np.arange(len(metrics))
    w = 0.20

    arms = [
        ("Unprimed Q4 (K=8)",   [6.21, 5.64, 5.21, 4.00], SLATE),
        ("CECP v1 -> Q4 (K=8)", [6.36, 4.71, 4.71, 3.29], AMBER),
        ("OFH v2 -> Q4 (K=8)",  [5.71, 4.21, 4.93, 5.36], "#5B9BD5"),
        ("OFH v3 -> Q4 (K=8)",  [5.93, 5.00, 5.36, 5.07], TEAL),
    ]
    for idx, (label, vals, col) in enumerate(arms):
        bars = ax1.bar(x + (idx - 1.5) * w, vals, width=w, label=label, color=col, edgecolor="white", linewidth=0.5)
        for b, v in zip(bars, vals):
            if idx in (1, 3):
                ax1.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.1f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics)
    ax1.set_ylim(0, 7.3)
    ax1.set_ylabel("Blind GPT-5.6 Luna Score (1–10)")
    ax1.set_title("(a) Top-2 Tournament Quality Profile on Qwen4-35B (n=14)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.6, loc="upper right", ncol=1)

    # Panel B: Order-swapped pairwise win rates (OFH vs Creative Priming baselines)
    matchups = [
        "OFH v3 vs CECP v1\n(Top-2 Q4, n=14)",
        "OFH v3 vs CECP v1\n(Unfiltered Q4, n=56)",
        "OFH v3 vs OFH v2\n(Top-2 Q4, n=14)",
        "OFH v3 vs CECP v1\n(Cross: Q4 vs 27B, n=56)",
        "OFH v1 vs CP-75\n(Top-2 27B, n=14)",
        "OFH v1 vs CECP v1\n(Unfiltered 27B, n=56)",
    ]
    f1_vals = [54.5, 54.8, 66.7, 77.5, 45.5, 48.8]
    f2_vals = [62.5, 55.0, 63.6, 75.6, 54.5, 56.0]

    y = np.arange(len(matchups))[::-1]
    h = 0.34
    b1 = ax2.barh(y + h / 2, f1_vals, height=h, color=BLUE, label="F1: Paradigm Shift", edgecolor="white")
    b2 = ax2.barh(y - h / 2, f2_vals, height=h, color=TEAL, label="F2: Clever & Workable", edgecolor="white")
    ax2.axvline(50.0, color="#333333", linestyle="--", linewidth=1.0, alpha=0.8)

    for bars, col in ((b1, BLUE), (b2, TEAL)):
        for bar in bars:
            val = bar.get_width()
            ax2.text(val + 1.2, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=7.5, fontweight="bold", color=col)

    ax2.set_yticks(y)
    ax2.set_yticklabels(matchups, fontsize=8.0)
    ax2.set_xlim(0, 96)
    ax2.set_xlabel("Order-Consistent Win Rate of OFH (%)")
    ax2.set_title("(b) Blind Sternlicht Pairwise Win Rates (GPT-5.6 Luna)", pad=20)
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False, fontsize=8.0, loc="lower center", bbox_to_anchor=(0.5, 1.005), ncol=2)

    plt.tight_layout(w_pad=2.0)
    plt.savefig(OUT / "fig_ofh_pareto.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ofh_pareto.pdf")


def make_fig2_evolution():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.6))

    # Panel A: Unfiltered n=56 progression across OFH v1 -> v2 -> v3 vs trained primers
    labels = ["CP-75\n(27B)", "CECP v1\n(27B)", "OFH v1\n(27B)", "CECP v1\n(Q4)", "OFH v2\n(Q4)", "OFH v3\n(Q4)"]
    n_vals = [6.00, 5.93, 5.61, 6.25, 5.82, 6.18]
    u_vals = [3.96, 4.00, 3.34, 4.50, 4.04, 4.52]
    p_vals = [3.29, 3.23, 4.82, 3.43, 5.20, 4.59]
    x = np.arange(len(labels))

    ax1.plot(x, n_vals, marker="o", linewidth=2.0, color=BLUE, label="Novelty (N)")
    ax1.plot(x, u_vals, marker="s", linewidth=2.0, color=AMBER, label="Utility (U)")
    ax1.plot(x, p_vals, marker="^", linewidth=2.0, color=TEAL, label="Parsimony (P)")
    ax1.axvline(2.5, color="#888888", linestyle=":", linewidth=1.1)
    ax1.text(1.0, 6.55, "qwen3.8:27b", ha="center", fontsize=8.0, color="#555555", style="italic")
    ax1.text(4.0, 6.55, "Qwen4-35B-A3B (4x faster)", ha="center", fontsize=8.0, color="#555555", style="italic")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(2.7, 6.85)
    ax1.set_ylabel("Mean Score (Unfiltered n=56)")
    ax1.set_title("(a) Iterative Progression: OFH v1 -> v2 -> v3 vs. Primers")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False, fontsize=7.8, loc="lower right")

    # Panel B: Architecture contrast schematic (Trained Creative Priming vs Zero-Training OFH v3)
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 6.4)
    ax2.axis("off")
    ax2.set_title("(b) Trained Creative Priming vs. Zero-Training OFH v3")

    def box(xc, yc, bw, bh, text, fc, ec, tc="#111111", fs=7.6, bold=False):
        r = patches.FancyBboxPatch((xc - bw / 2, yc - bh / 2), bw, bh, boxstyle="round,pad=0.08,rounding_size=0.18", facecolor=fc, edgecolor=ec, linewidth=1.1)
        ax2.add_patch(r)
        ax2.text(xc, yc, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal")

    def arrow(x0, y0, x1, y1, col="#444444"):
        ax2.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=col, lw=1.2))

    # Row 1: Trained Creative Priming
    ax2.text(0.1, 5.75, "Trained Creative Priming (CP-75 / CECP v1)", fontsize=8.4, fontweight="bold", color=AMBER)
    box(1.5, 4.75, 2.5, 1.15, "Offline GRPO\n8B LoRA Primer\n(30–45 min train)", "#FDF5EC", AMBER, fs=7.3)
    box(4.8, 4.75, 2.3, 1.15, "Sample K=8\nFree-Form\nPrimers", "#FDF5EC", AMBER, fs=7.3)
    box(8.2, 4.75, 2.8, 1.15, "Frozen Responder\n(TRANSFER_PROMPT)\n+ Gate & Tournament", "#F4F7FA", BLUE, fs=7.3)
    arrow(2.85, 4.75, 3.55, 4.75, AMBER)
    arrow(6.05, 4.75, 6.70, 4.75, AMBER)

    # Row 2: Zero-Training OFH v3
    ax2.text(0.1, 3.25, "Zero-Training OFH v3 (McCaffrey GPT + Active Lever)", fontsize=8.4, fontweight="bold", color=TEAL)
    box(1.5, 2.05, 2.6, 1.55, "Step 1A: Problem GPT\nBan default modality;\n12 Obscure Features\nx Active Levers", "#ECF7F5", TEAL, fs=7.1)
    box(4.8, 2.05, 2.3, 1.55, "Step 1B: Pruner\nDrop weak passive\ntweaks & duplicates\n(12 -> Top 8)", "#ECF7F5", TEAL, fs=7.1)
    box(8.2, 2.05, 2.8, 1.55, "Same Frozen Responder\n(TRANSFER_PROMPT)\n+ Gate & Tournament", "#F4F7FA", BLUE, fs=7.3)
    arrow(2.90, 2.05, 3.55, 2.05, TEAL)
    arrow(6.05, 2.05, 6.70, 2.05, TEAL)

    ax2.text(5.0, 0.55, "Zero weight training  |  Zero adapter VRAM  |  Same responder & evaluation harness", ha="center", fontsize=7.6, color="#333333", style="italic")

    plt.tight_layout(w_pad=1.6)
    plt.savefig(OUT / "fig_ofh_evolution.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Saved fig_ofh_evolution.pdf")


if __name__ == "__main__":
    make_fig1_scores_and_pairwise()
    make_fig2_evolution()
