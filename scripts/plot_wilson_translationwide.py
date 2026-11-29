#!/usr/bin/env python3
"""Plot each supplied span's mean cosine similarity to the other eleven (Figure 2).

Wilson's individual pairwise profile is shown in Figure 3 (plot_wilson_many_turns.py)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "manuscript" / "analysis"
FIGURES = ROOT / "manuscript" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    metrics = pd.read_csv(ANALYSIS / "wilson_translationwide_outlier_metrics_C.csv")

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update({
        "font.family": "DejaVu Serif",
        "font.size": 10,
        "axes.titleweight": "bold",
        "axes.labelweight": "bold",
        "axes.edgecolor": "#3e4650",
        "grid.color": "#d7dce1",
        "grid.linewidth": 0.65,
    })

    fig, ax = plt.subplots(figsize=(7.2, 5.9))
    fig.patch.set_facecolor("white")
    axes = [ax]

    # A: One overall descriptive location measure per supplied span.
    order = metrics.sort_values("mean_cosine_to_others", ascending=True)
    colors = ["#b74f4c" if value == "Wilson" else "#5d7f9e" for value in order["translation_id"]]
    axes[0].barh(order["translation_id"], order["mean_cosine_to_others"], color=colors, height=0.72)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.2, 0.55)
    axes[0].set_xlabel(f"Mean cosine similarity to the other {len(order) - 1} spans")
    axes[0].set_title("Overall descriptive proximity")
    wilson = order.loc[order["translation_id"].eq("Wilson")].iloc[0]
    y = list(order["translation_id"]).index("Wilson")
    axes[0].annotate(
        f"Wilson: rank {y + 1} of {len(order)}\nfrom lowest proximity",
        xy=(wilson["mean_cosine_to_others"], y),
        xytext=(0.53, y - 1.2),
        ha="right",
        va="center",
        fontsize=8.6,
        color="#7c2b29",
        arrowprops={"arrowstyle": "-", "color": "#7c2b29", "lw": 1.0},
    )

    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

    fig.text(
        0.5,
        0.015,
        "Fixed all-MiniLM-L6-v2 representation; descriptive comparison of the 15 English spans only.\n"
        "It does not measure translation quality, Greek lexical equivalence, authorial intention, or reception.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#4d5661",
    )
    fig.subplots_adjust(left=0.18, right=0.97, top=0.92, bottom=0.2)
    output = FIGURES / "wilson_translationwide_descriptive_profile.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
