#!/usr/bin/env python3
"""Generate the frozen qid-clustered budget--accuracy frontier."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "results/full_500/stats_dual_score_v2/analysis.json"

COLORS = {
    "safe_first": "#009E73",
    "random": "#7A7A7A",
    "freq": "#E69F00",
    "bm25": "#0072B2",
    "allstore": "#202124",
    "full_context": "#7B61A8",
}


def method_point(data: dict, name: str) -> tuple[float, float, float]:
    row = data["methods"][name]
    mean = row["accuracy_expected_seed"]
    lo, hi = row["accuracy_qid_bootstrap_ci95"]
    return mean, mean - lo, hi - mean


def main() -> None:
    data = json.loads(ANALYSIS.read_text())["scores"]["co_check"]
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 9,
        "legend.fontsize": 7.6,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
    })

    fig, ax = plt.subplots(figsize=(6.75, 2.85))
    specifications = [
        ("safe_first", "Safe-first", "o", "-", 2.2),
        ("random", "Random", "s", "-", 1.6),
        ("freq", "Frequency", "^", "-", 1.6),
        ("bm25", "BM25 (query-aware)", "D", "--", 1.8),
    ]
    for method, label, marker, linestyle, width in specifications:
        xs = [50, 75]
        points = [method_point(data, f"{method}@0.5"), method_point(data, f"{method}@0.75")]
        ys = [point[0] for point in points]
        yerr = [[point[1] for point in points], [point[2] for point in points]]
        ax.errorbar(
            xs, ys, yerr=yerr, label=label, marker=marker,
            color=COLORS[method], linestyle=linestyle, linewidth=width,
            markersize=5.3, capsize=2.8, capthick=1.0, zorder=3,
        )

    allstore, all_lo, all_hi = method_point(data, "allstore@1.0")
    ax.errorbar(
        [100], [allstore], yerr=[[all_lo], [all_hi]], marker="P",
        markersize=6, color=COLORS["allstore"], capsize=2.8,
        linestyle="none", label="All-store", zorder=4,
    )
    gap = 100 * (method_point(data, "bm25@0.5")[0] - method_point(data, "safe_first@0.5")[0])
    ax.annotate(
        f"{gap:+.1f} pp observed query-access gap",
        xy=(50, method_point(data, "bm25@0.5")[0]),
        xytext=(57.5, 0.76),
        arrowprops={"arrowstyle": "->", "color": COLORS["bm25"], "lw": 0.9},
        color=COLORS["bm25"], fontsize=7.7, ha="left",
    )
    ax.set_xlabel("Canonical entries retained (%)")
    ax.set_ylabel("Primary co-check score")
    ax.set_xticks([50, 75, 100])
    ax.set_xlim(47, 103)
    ax.set_ylim(0.25, 0.82)
    ax.legend(ncol=3, loc="lower right", columnspacing=1.0, handlelength=2.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_budget_frontier.pdf")
    fig.savefig(OUT / "fig_budget_frontier.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
