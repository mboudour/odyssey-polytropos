#!/usr/bin/env python3
"""Plot a transparent descriptive profile of Wilson within the 12 supplied spans."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "manuscript" / "analysis"
FIGURES = ROOT / "manuscript" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def main() -> None:
    metrics = pd.read_csv(ANALYSIS / "wilson_translationwide_outlier_metrics.csv")
    pairs = pd.read_csv(ANALYSIS / "wilson_translationwide_pairwise_cosines.csv")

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

    fig, axes = plt.subplots(
        1, 2, figsize=(12.7, 5.9), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # A: One overall descriptive location measure per supplied span.
    order = metrics.sort_values("mean_cosine_to_other_11", ascending=True)
    colors = ["#b74f4c" if value == "Wilson" else "#5d7f9e" for value in order["translation_id"]]
    axes[0].barh(order["translation_id"], order["mean_cosine_to_other_11"], color=colors, height=0.72)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.08, 0.43)
    axes[0].set_xlabel("Mean cosine similarity to the other 11 supplied spans")
    axes[0].set_title("A. Overall descriptive proximity")
    wilson = order.loc[order["translation_id"].eq("Wilson")].iloc[0]
    y = list(order["translation_id"]).index("Wilson")
    axes[0].annotate(
        "Wilson: rank 5 of 12\nfrom lowest proximity",
        xy=(wilson["mean_cosine_to_other_11"], y),
        xytext=(0.405, y - 1.2),
        ha="right",
        va="center",
        fontsize=8.6,
        color="#7c2b29",
        arrowprops={"arrowstyle": "-", "color": "#7c2b29", "lw": 1.0},
    )

    # B: Wilson's individual pairwise similarities, labelled by other translation.
    subset = pairs.loc[pairs["translation_a"].eq("Wilson") | pairs["translation_b"].eq("Wilson")].copy()
    subset["other"] = np.where(subset["translation_a"].eq("Wilson"), subset["translation_b"], subset["translation_a"])
    subset = subset.sort_values("cosine_similarity", ascending=True)
    axes[1].barh(subset["other"], subset["cosine_similarity"], color="#8ba8be", height=0.70)
    # Begin at zero so the two lower cosine values and their labels are not clipped.
    axes[1].set_xlim(0.0, 0.63)
    axes[1].margins(y=0.035)
    axes[1].set_xlabel("Cosine similarity to Wilson’s ‘a complicated man’")
    axes[1].set_title("B. Wilson’s pairwise profile")
    for iy, (_, row) in enumerate(subset.iterrows()):
        axes[1].text(
            row["cosine_similarity"] + 0.010,
            iy,
            f"{row['cosine_similarity']:.3f}",
            va="center",
            fontsize=8.3,
            color="#384958",
        )

    for ax, panel in zip(axes, ["A", "B"]):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.text(-0.12, 1.05, panel, transform=ax.transAxes, fontsize=13, fontweight="bold", color="#263746")

    fig.text(
        0.5,
        0.015,
        "Fixed all-MiniLM-L6-v2 representation; descriptive comparison of the 12 pre-extracted English spans only.\n"
        "It does not measure translation quality, Greek lexical equivalence, authorial intention, or reception.",
        ha="center",
        va="bottom",
        fontsize=8.5,
        color="#4d5661",
    )
    fig.subplots_adjust(left=0.12, right=0.98, top=0.88, bottom=0.18, wspace=0.37)
    output = FIGURES / "wilson_translationwide_descriptive_profile.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    print(output)


if __name__ == "__main__":
    main()
