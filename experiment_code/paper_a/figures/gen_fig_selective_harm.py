#!/usr/bin/env python3
"""Generate excess-DiD and essential-survival panels from the frozen analysis."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "results/full_500/stats_dual_score_v2/analysis.json"

GREEN = "#009E73"
GRAY = "#7A7A7A"
ORANGE = "#E69F00"
INK = "#202124"


def main() -> None:
    data = json.loads(ANALYSIS.read_text())["scores"]["co_check"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.labelsize": 8.5,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "legend.fontsize": 7.5,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.15,
    })

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(6.75, 2.85),
                                   gridspec_kw={"width_ratios": [1.08, 1.0]})

    forest_rows = [
        ("Frequency @75%", "freq@0.75", ORANGE, "^"),
        ("Frequency @50%", "freq@0.5", ORANGE, "^"),
        ("Safe-first @75%", "safe_first@0.75", GREEN, "o"),
        ("Safe-first @50%", "safe_first@0.5", GREEN, "o"),
    ]
    y = np.arange(len(forest_rows))[::-1]
    for yi, (label, key, color, marker) in zip(y, forest_rows):
        row = data["excess_did"][key]
        point = row["excess_did"]
        lo, hi = row["stratified_qid_bootstrap_ci95"]
        ax0.errorbar(
            point, yi, xerr=[[point - lo], [hi - point]], fmt=marker,
            color=color, markersize=5.5, capsize=3, linewidth=1.6,
            markerfacecolor=color, zorder=3,
        )
        if key == "freq@0.5" and (lo > 0 or hi < 0):
            ax0.text(hi + 0.012, yi, "CI excludes 0", va="center",
                     color=ORANGE, fontsize=7.2, weight="bold")
    ax0.axvline(0, color=INK, linewidth=1.0, linestyle="--")
    ax0.set_yticks(y)
    ax0.set_yticklabels([row[0] for row in forest_rows])
    ax0.set_xlim(-0.24, 0.37)
    ax0.set_xlabel("Excess DiD vs random\n(positive = larger low-high gap)")
    ax0.set_title("a  Primary co-check group gap", loc="left")

    methods = ["safe_first", "random", "freq"]
    labels = ["Safe-first", "Random", "Frequency"]
    colors = [GREEN, GRAY, ORANGE]
    budgets = [0.75, 0.5]
    x = np.arange(len(methods))
    width = 0.34
    for j, budget in enumerate(budgets):
        means, lower, upper = [], [], []
        for method in methods:
            row = data["methods"][f"{method}@{budget}"]
            mean = row["essential_survival_expected_seed"]
            lo, hi = row["essential_survival_qid_bootstrap_ci95"]
            means.append(mean)
            lower.append(mean - lo)
            upper.append(hi - mean)
        offsets = x + (j - 0.5) * width
        bars = ax1.bar(
            offsets, means, width * 0.88, color=colors,
            alpha=1.0 if budget == 0.75 else 0.48,
            edgecolor=colors, linewidth=1.0,
            label=f"{int(budget * 100)}% retained", zorder=2,
        )
        ax1.errorbar(offsets, means, yerr=[lower, upper], fmt="none",
                     ecolor=INK, capsize=2, linewidth=0.8, zorder=3)
        for bar, value in zip(bars, means):
            ax1.text(bar.get_x() + bar.get_width() / 2, value + 0.023,
                     f"{value:.3f}", ha="center", va="bottom", fontsize=6.6)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Essential-evidence survival")
    ax1.set_ylim(0.47, 1.0)
    ax1.set_title("b  Evidence preserved", loc="left")
    ax1.legend(loc="lower left", frameon=False)

    fig.tight_layout(w_pad=1.3)
    fig.savefig(OUT / "fig_selective_harm.pdf")
    fig.savefig(OUT / "fig_selective_harm.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
