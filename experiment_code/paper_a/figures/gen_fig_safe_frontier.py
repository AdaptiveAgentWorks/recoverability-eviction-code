#!/usr/bin/env python3
"""Generate Paper A Figure 1: backing stores and the safe-eviction frontier."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle


OUT = Path(__file__).resolve().parent

# Okabe--Ito-derived, colorblind-safe palette. Meaning is also encoded by labels
# and line patterns, so the figure remains interpretable in grayscale.
INK = "#202124"
MUTED = "#5F6368"
LIGHT = "#F7F7F5"
BLUE = "#0072B2"
BLUE_BG = "#E8F3F8"
GREEN = "#009E73"
GREEN_BG = "#E7F4EF"
ORANGE = "#E69F00"
ORANGE_BG = "#FBF1D8"
RED = "#D55E00"
RED_BG = "#F8E9E3"
PURPLE = "#7B61A8"


def rounded_box(ax, xy, width, height, text, *, fc="white", ec="#C7C7C7",
                lw=1.2, fontsize=9, weight="normal", color=INK,
                linestyle="-", zorder=2):
    x, y = xy
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.015,rounding_size=0.06",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=linestyle,
        zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text, ha="center", va="center",
            fontsize=fontsize, weight=weight, color=color, linespacing=1.2,
            zorder=zorder + 1)
    return box


def arrow(ax, start, end, *, color=MUTED, lw=1.4, style="-|>",
          linestyle="-", mutation_scale=11, connectionstyle="arc3"):
    patch = FancyArrowPatch(
        start, end, arrowstyle=style, color=color, linewidth=lw,
        linestyle=linestyle, mutation_scale=mutation_scale,
        connectionstyle=connectionstyle, shrinkA=2, shrinkB=2, zorder=3,
    )
    ax.add_patch(patch)
    return patch


def panel(ax, x, y, w, h, label, title, accent):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.05",
        facecolor=LIGHT, edgecolor="#D7D7D4", linewidth=0.9, zorder=0,
    ))
    ax.add_patch(Rectangle((x, y), 0.055, h, facecolor=accent,
                           edgecolor="none", zorder=1))
    ax.text(x + 0.10, y + h - 0.18, label, fontsize=9, weight="bold",
            color=accent, va="top")
    ax.text(x + 0.43, y + h - 0.18, title, fontsize=10.5, weight="bold",
            color=INK, va="top")


def main() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 9,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.03,
    })

    fig, ax = plt.subplots(figsize=(13.6, 4.85))
    ax.set_xlim(0, 13.6)
    ax.set_ylim(0, 4.85)
    ax.axis("off")

    # Panel A: construction before the future query exists.
    panel(ax, 0.08, 0.45, 3.10, 4.15, "A", "Query-agnostic construction", BLUE)
    rounded_box(ax, (0.32, 2.67), 0.72, 1.02,
                "Raw\nsessions", fc="white", ec=BLUE, weight="bold")
    rounded_box(ax, (1.30, 2.55), 1.12, 1.26,
                "Extract atomic\nuser facts\n+ consolidate", fc=BLUE_BG,
                ec=BLUE, weight="bold")
    arrow(ax, (1.04, 3.18), (1.30, 3.18), color=BLUE)
    arrow(ax, (2.42, 3.18), (2.66, 3.18), color=BLUE)

    rounded_box(ax, (2.66, 2.31), 0.32, 0.32, "", fc="white", ec="#A0A0A0")
    rounded_box(ax, (2.66, 2.72), 0.32, 0.32, "", fc=BLUE_BG, ec=BLUE, lw=1.8)
    rounded_box(ax, (2.66, 3.13), 0.32, 0.32, "", fc="white", ec="#A0A0A0")
    rounded_box(ax, (2.66, 3.54), 0.32, 0.32, "", fc="white", ec="#A0A0A0")
    ax.text(2.82, 2.08, "Canonical\nstore $\\mathcal{M}_0$", ha="center", va="top",
            fontsize=8.5, color=INK)
    ax.annotate("target $m_i$", xy=(2.66, 2.88), xytext=(2.05, 2.22),
                fontsize=8, color=BLUE, ha="center",
                arrowprops={"arrowstyle": "->", "color": BLUE, "lw": 1.0})

    rounded_box(ax, (0.42, 0.80), 2.38, 0.68,
                "Future query $q$ is unavailable", fc="white", ec=PURPLE,
                color=PURPLE, weight="bold", linestyle="--")
    ax.plot([0.72, 2.52], [0.87, 1.41], color=PURPLE, lw=1.8, alpha=0.8)

    # Panel B: two independent backing-store questions.
    panel(ax, 3.34, 0.45, 4.62, 4.15, "B", "Counterfactual recoverability probe", BLUE)
    rounded_box(ax, (3.63, 2.67), 0.93, 0.98,
                "Remove\ntarget $m_i$", fc=BLUE_BG, ec=BLUE, weight="bold")

    rounded_box(ax, (4.83, 3.12), 1.48, 0.78,
                "Store channel\nTop-8 lexical neighbors", fc="white", ec=BLUE,
                fontsize=7.8, weight="bold")
    rounded_box(ax, (4.83, 1.72), 1.48, 0.78,
                "World channel\nNo user history", fc="white", ec=BLUE,
                fontsize=8.2, weight="bold")
    arrow(ax, (4.56, 3.27), (4.83, 3.51), color=BLUE)
    arrow(ax, (4.56, 3.02), (4.83, 2.11), color=BLUE)

    rounded_box(ax, (6.64, 2.47), 1.08, 1.05,
                "Each verdict\nfull / partial / none", fc=BLUE_BG, ec=BLUE,
                fontsize=7.7, weight="bold")
    arrow(ax, (6.31, 3.51), (6.64, 3.18), color=BLUE)
    arrow(ax, (6.31, 2.11), (6.64, 2.79), color=BLUE)
    rounded_box(ax, (5.05, 0.78), 2.26, 0.55,
                "Recheck partial verdicts with a second model", fc="white",
                ec="#8A8A8A", fontsize=7.7, linestyle="--")
    arrow(ax, (6.18, 1.33), (7.02, 2.47), color="#8A8A8A", lw=1.0,
          linestyle="--", connectionstyle="arc3,rad=-0.18")
    ax.text(6.88, 1.52, "$r(m_i)=\\min(r_{store},r_{world})$",
            fontsize=7.8, weight="bold", color=INK, ha="center")

    # Panel C: exact three-way interpretation and conservative policy.
    panel(ax, 8.12, 0.45, 5.40, 4.15, "C", "Initial scores and budgeted eviction", GREEN)
    rounded_box(ax, (8.42, 3.26), 1.60, 0.72,
                "$r=0$  Initial full\nPRIORITY POOL", fc=GREEN_BG, ec=GREEN,
                color=INK, weight="bold", lw=1.5)
    rounded_box(ax, (8.42, 2.17), 1.60, 0.72,
                "$r=0.5$  Partial only\nBOUNDARY", fc=ORANGE_BG, ec=ORANGE,
                color=INK, weight="bold", lw=1.5)
    rounded_box(ax, (8.42, 1.08), 1.60, 0.72,
                "$r=1$  No detected backing\nRESIDUAL", fc=RED_BG, ec=RED,
                color=INK, weight="bold", lw=1.5)

    rounded_box(ax, (10.50, 3.26), 1.33, 0.72,
                "Evict first", fc=GREEN_BG, ec=GREEN, color=GREEN,
                weight="bold")
    rounded_box(ax, (10.50, 1.61), 1.33, 1.03,
                "NON-SAFE POOL\nRandom residual order\nonly if required", fc="white",
                ec="#777777", fontsize=7.8, weight="bold")
    arrow(ax, (10.02, 3.62), (10.50, 3.62), color=GREEN)
    arrow(ax, (10.02, 2.53), (10.50, 2.28), color=ORANGE)
    arrow(ax, (10.02, 1.44), (10.50, 1.96), color=RED)

    rounded_box(ax, (12.13, 2.48), 1.08, 0.98,
                "Retained\nstore\n$\\mathcal{M}_B$", fc=BLUE_BG, ec=BLUE,
                weight="bold")
    arrow(ax, (11.83, 3.62), (12.13, 3.13), color=GREEN)
    arrow(ax, (11.83, 2.12), (12.13, 2.80), color="#777777")

    rounded_box(ax, (11.87, 0.79), 1.42, 0.62,
                "Future $q$ arrives\nafter compression", fc="white", ec=PURPLE,
                color=PURPLE, fontsize=8, weight="bold", linestyle="--")
    arrow(ax, (12.58, 1.41), (12.65, 2.48), color=PURPLE, lw=1.1,
          linestyle="--")

    ax.text(6.80, 0.10,
            "Initial recoverability guides deletion priority; supporting entries may be jointly removed.",
            ha="center", va="bottom", fontsize=9.2, color=INK, weight="bold")

    fig.savefig(OUT / "fig_safe_frontier.pdf")
    fig.savefig(OUT / "fig_safe_frontier.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
