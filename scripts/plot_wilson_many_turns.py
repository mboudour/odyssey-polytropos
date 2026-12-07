#!/usr/bin/env python3
"""Figure 3: Wilson-centered anchor comparison for the fifteen English spans (version C).

Panel A ranks Wilson's cosine similarity to the other fourteen spans, with the three
many-ways/turns anchors in blue and the anchor and other-span means as lines.
Panel B shows the PCA coordinates of Figure 1 with Wilson and the anchors highlighted.

Usage (from the repository root):  python3 scripts/plot_wilson_many_turns.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "manuscript" / "analysis"
FIGURES = ROOT / "manuscript" / "figures"
PAIRWISE = ANALYSIS / "wilson_many_turns_pairwise_cosines_C.csv"
SUMMARY = ANALYSIS / "wilson_many_turns_anchor_summary_C.csv"
MAP = ROOT / "data" / "english_rendering_pca_C.csv"
ANCHORS = {"Lattimore", "Fagles", "Verity"}
OFFSETS = {"Lattimore": (8, 7), "Verity": (8, -15), "Lawrence": (-76, -6), "Mandelbaum": (8, -17),
           "Murray": (8, 5), "Fagles": (-52, -18), "Pope": (-40, -16), "Chapman": (8, -14), "Wilson": (10, 6),
           "Fitzgerald": (-88, -5), "Cowper": (-62, 6), "Rieu": (8, 5), "Butcher": (8, 5), "Butler": (8, 5),
           "Lombardo": (8, 5)}


def main():
    pairwise = pd.read_csv(PAIRWISE)
    summary = pd.read_csv(SUMMARY).set_index("metric")["value"]
    mapping = pd.read_csv(MAP)
    anchor_mean = float(summary["Wilson mean cosine to explicit turn-phrase anchors"])
    other_mean = float(summary["Wilson mean cosine to other non-anchor renderings"])

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 12})
    fig, (ax_bar, ax_pca) = plt.subplots(1, 2, figsize=(13.0, 6.4),
                                         gridspec_kw={"width_ratios": [1.0, 1.1]})

    df = pairwise.sort_values("cosine_similarity")
    colors = ["#196f8c" if t in ANCHORS else "#aab7c4" for t in df["comparison_translation"]]
    ax_bar.barh([t.replace("Butcher", "Butcher–Lang") for t in df["comparison_translation"]], df["cosine_similarity"], color=colors, height=0.68)
    ax_bar.set_xlim(0, 0.6)
    ax_bar.axvline(anchor_mean, color="#196f8c", lw=1.5, ls="--")
    ax_bar.axvline(other_mean, color="#6c757d", lw=1.2, ls=":")
    ax_bar.text(anchor_mean + 0.006, len(df) - 0.3, f"anchor mean {anchor_mean:.3f}",
                color="#0f4c64", fontsize=11)
    ax_bar.text(other_mean - 0.006, -0.9, f"other-span mean {other_mean:.3f}",
                color="#3c454e", fontsize=11, ha="right")
    ax_bar.set_ylim(-1.3, len(df) - 0.1)
    ax_bar.set_xlabel("Cosine similarity to Wilson's 'a complicated man'")
    ax_bar.set_title("A. Wilson-centered profile", loc="left", fontweight="bold")

    for _, r in mapping.iterrows():
        name = r["translation_id"]
        if name == "Wilson":
            style = dict(s=110, marker="D", color="#b23a48", zorder=4)
        elif name in ANCHORS:
            style = dict(s=75, color="#196f8c", zorder=3)
        else:
            style = dict(s=60, color="#8fa1b1", zorder=2)
        ax_pca.scatter(r["pca_1"], r["pca_2"], edgecolor="white", linewidth=0.8, **style)
        dx, dy = OFFSETS.get(name, (8, 4))
        bold = name == "Wilson" or name in ANCHORS
        ax_pca.annotate(name.replace("Butcher", "Butcher–Lang"), (r["pca_1"], r["pca_2"]), xytext=(dx, dy), textcoords="offset points",
                        fontsize=12, fontweight="bold" if bold else "normal",
                        color="#b23a48" if name == "Wilson" else ("#0f4c64" if bold else "#333333"))
    w = mapping.set_index("translation_id").loc["Wilson"]
    for a in ANCHORS:
        p = mapping.set_index("translation_id").loc[a]
        ax_pca.plot([w["pca_1"], p["pca_1"]], [w["pca_2"], p["pca_2"]], color="#9ebdca", lw=1, ls="--", zorder=1)
    ax_pca.set_xlabel("PC 1")
    ax_pca.set_ylabel("PC 2")
    ax_pca.margins(x=0.18, y=0.1)
    ax_pca.set_title("B. Orientation in the PCA map of Figure 1", loc="left", fontweight="bold")
    for ax in (ax_bar, ax_pca):
        ax.grid(color="#d7dde4", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "wilson_many_turns_comparison.png"
    fig.savefig(out, dpi=300)
    print(out)


if __name__ == "__main__":
    main()
