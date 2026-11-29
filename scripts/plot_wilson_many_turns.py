#!/usr/bin/env python3
"""Plot the reviewer-free Wilson–many-turns supplementary comparison.

Panel A reports Wilson's cosine similarities to the other supplied English spans.
Panel B reuses the existing two-dimensional PCA coordinates as a visual orientation
only. The plot does not claim semantic equivalence or translation correctness.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
ANALYSIS = PROJECT / "manuscript" / "analysis"
FIGURES = PROJECT / "manuscript" / "figures"

PAIRWISE = ANALYSIS / "wilson_many_turns_pairwise_cosines.csv"
SUMMARY = ANALYSIS / "wilson_many_turns_anchor_summary.csv"
MAP = DATA / "english_rendering_embedding_map.csv"
OUTPUT = FIGURES / "wilson_many_turns_comparison.png"

ANCHOR_IDS = {"E005", "E007", "E011"}
WILSON_ID = "E012"


def main() -> None:
    for path in (PAIRWISE, SUMMARY, MAP):
        if not path.exists():
            raise FileNotFoundError(f"Required input missing: {path}")

    FIGURES.mkdir(parents=True, exist_ok=True)
    pairwise = pd.read_csv(PAIRWISE)
    summary = pd.read_csv(SUMMARY)
    mapping = pd.read_csv(MAP)

    anchor_mean = float(
        summary.loc[
            summary["metric"] == "Wilson mean cosine to explicit turn-phrase anchors", "value"
        ].iloc[0]
    )
    nonanchor_mean = float(
        summary.loc[
            summary["metric"] == "Wilson mean cosine to other non-anchor renderings", "value"
        ].iloc[0]
    )

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 9,
            "axes.titleweight": "bold",
            "axes.labelcolor": "#1f2933",
            "text.color": "#1f2933",
            "axes.edgecolor": "#4a5568",
            "grid.color": "#d7dde4",
            "grid.linewidth": 0.65,
        }
    )

    fig, (ax_bar, ax_pca) = plt.subplots(
        1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.patch.set_facecolor("white")

    # Panel A: ranked Wilson-centered profile.
    plot_df = pairwise.sort_values("cosine_similarity", ascending=True).copy()
    colors = np.where(
        plot_df["is_explicit_turn_phrase_anchor"], "#196f8c", "#aab7c4"
    )
    labels = plot_df["comparison_translation"].tolist()
    y = np.arange(len(plot_df))
    ax_bar.barh(y, plot_df["cosine_similarity"], color=colors, height=0.68, edgecolor="none")
    ax_bar.set_yticks(y, labels)
    ax_bar.set_xlim(0, 0.80)
    ax_bar.set_xlabel("Cosine similarity to Wilson’s ‘a complicated man’")
    ax_bar.set_title("A. Wilson-centered profile", loc="left", pad=10)
    ax_bar.axvline(anchor_mean, color="#196f8c", lw=1.5, ls="--", zorder=3)
    ax_bar.axvline(nonanchor_mean, color="#6c757d", lw=1.2, ls=":", zorder=3)
    ax_bar.text(
        anchor_mean + 0.012,
        len(plot_df) - 0.42,
        f"turn-phrase mean = {anchor_mean:.3f}",
        color="#0f4c64",
        fontsize=8,
        va="center",
    )
    ax_bar.text(
        nonanchor_mean + 0.012,
        0.42,
        f"other-span mean = {nonanchor_mean:.3f}",
        color="#56616b",
        fontsize=8,
        va="center",
    )
    ax_bar.text(
        0.01,
        -0.17,
        "Blue = Fagles, Lattimore, and Verity: selected by explicit\n‘twists/turns/ways’ wording, not by the provisional labels.",
        transform=ax_bar.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color="#495057",
    )

    # Panel B: reuse original PCA map and highlight the selected relation.
    others = mapping.loc[~mapping["rendering_id"].isin(ANCHOR_IDS | {WILSON_ID})]
    anchors = mapping.loc[mapping["rendering_id"].isin(ANCHOR_IDS)]
    wilson = mapping.loc[mapping["rendering_id"] == WILSON_ID].iloc[0]

    ax_pca.scatter(
        others["pca_1"], others["pca_2"], s=48, color="#b6c2cc", edgecolor="white", linewidth=0.8, zorder=2
    )
    ax_pca.scatter(
        anchors["pca_1"], anchors["pca_2"], s=72, color="#196f8c", edgecolor="white", linewidth=0.9, zorder=3
    )
    ax_pca.scatter(
        [wilson["pca_1"]], [wilson["pca_2"]], s=105, marker="D", color="#b23a48", edgecolor="white", linewidth=1.0, zorder=4
    )
    for _, anchor in anchors.iterrows():
        ax_pca.plot(
            [wilson["pca_1"], anchor["pca_1"]],
            [wilson["pca_2"], anchor["pca_2"]],
            color="#9ebdca", lw=1.0, ls="--", zorder=1,
        )

    offsets = {
        "Butcher": (0.014, 0.026),
        "Butler": (0.018, -0.070),
        "Chapman": (-0.15, 0.024),
        "Cowper": (0.020, -0.012),
        "Fagles": (-0.110, -0.050),
        "Fitzgerald": (0.020, 0.050),
        "Lattimore": (-0.100, 0.032),
        "Lombardo": (0.014, -0.035),
        "Pope": (0.014, 0.025),
        "Rieu": (0.014, 0.025),
        "Verity": (-0.100, 0.032),
        "Wilson": (0.014, -0.040),
    }
    for _, row in mapping.iterrows():
        dx, dy = offsets[row["translation_id"]]
        color = "#8f2635" if row["rendering_id"] == WILSON_ID else ("#0f4c64" if row["rendering_id"] in ANCHOR_IDS else "#56616b")
        weight = "bold" if row["rendering_id"] in ANCHOR_IDS | {WILSON_ID} else "normal"
        ax_pca.text(row["pca_1"] + dx, row["pca_2"] + dy, row["translation_id"], fontsize=7.5, color=color, weight=weight)

    ax_pca.set_xlim(-0.72, 0.42)
    ax_pca.set_ylim(-0.48, 0.72)
    ax_pca.axhline(0, color="#d7dde4", lw=0.7, zorder=0)
    ax_pca.axvline(0, color="#d7dde4", lw=0.7, zorder=0)
    ax_pca.set_xlabel("Existing PCA dimension 1")
    ax_pca.set_ylabel("Existing PCA dimension 2")
    ax_pca.set_title("B. Orientation in the existing PCA map", loc="left", pad=10)
    ax_pca.text(
        0.02,
        -0.17,
        "Diamond = Wilson; blue circles = explicit turn-phrase anchors.\nPCA is displayed for orientation, not distance testing.",
        transform=ax_pca.transAxes,
        ha="left",
        va="top",
        fontsize=7.7,
        color="#495057",
    )

    for ax in (ax_bar, ax_pca):
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", which="major", labelsize=8)

    fig.suptitle(
        "‘Complicated’ and the supplied ‘many-turns’ renderings: a descriptive comparison",
        x=0.07,
        y=1.02,
        ha="left",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.subplots_adjust(left=0.10, right=0.985, top=0.84, bottom=0.24, wspace=0.32)
    fig.savefig(OUTPUT, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"Wrote {OUTPUT}")


if __name__ == "__main__":
    main()
