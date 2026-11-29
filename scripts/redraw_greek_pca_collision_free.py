#!/usr/bin/env python3
"""Redraw the Greek stem-centroid PCA map with collision-free labels.

The script does not change the PCA coordinates, stem keys, cluster assignments, or
underlying embeddings. It only adjusts annotation positions and records them for audit.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from adjustText import adjust_text
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "embedding_exploration"
MAP_PATH = OUT / "greek_stem_centroid_map.csv"
FIGURE_PATH = OUT / "greek_stem_centroid_pca.png"
BACKUP_PATH = OUT / "greek_stem_centroid_pca_original.png"
LABEL_AUDIT_PATH = OUT / "greek_stem_centroid_pca_label_positions.csv"


def main() -> None:
    if not MAP_PATH.exists():
        raise FileNotFoundError(MAP_PATH)

    # Preserve the pre-correction figure once, so the graphical revision is auditable.
    if FIGURE_PATH.exists() and not BACKUP_PATH.exists():
        shutil.copy2(FIGURE_PATH, BACKUP_PATH)

    df = pd.read_csv(MAP_PATH)
    required = {"stem_key", "pca_1", "pca_2", "cluster"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.unicode_minus": False,
        "font.size": 11.5,
    })
    fig, ax = plt.subplots(figsize=(11.6, 8.0), dpi=240)

    clusters = sorted(df["cluster"].dropna().unique())
    palette = plt.get_cmap("tab10")
    for index, cluster in enumerate(clusters):
        subset = df[df["cluster"] == cluster]
        ax.scatter(
            subset["pca_1"], subset["pca_2"],
            s=125,
            alpha=0.90,
            color=palette(index % 10),
            edgecolor="white",
            linewidth=0.8,
            label=f"display cluster {int(cluster)}",
            zorder=3,
        )

    # Start labels at their vector coordinates. adjustText moves only the display labels.
    texts = [
        ax.text(
            row.pca_1,
            row.pca_2,
            row.stem_key,
            fontsize=12.8,
            fontweight="medium",
            color="#202020",
            zorder=5,
        )
        for row in df.itertuples(index=False)
    ]

    adjust_text(
        texts,
        x=df["pca_1"].tolist(),
        y=df["pca_2"].tolist(),
        ax=ax,
        expand=(1.25, 1.45),
        force_text=(0.70, 0.92),
        force_static=(0.42, 0.50),
        force_pull=(0.06, 0.08),
        max_move=(260, 260),
        min_arrow_len=10,
        arrowprops={
            "arrowstyle": "-",
            "color": "#6B7280",
            "lw": 0.55,
            "alpha": 0.82,
        },
        only_move={"text": "xy", "static": "xy", "explode": "xy", "pull": "xy"},
        ensure_inside_axes=True,
        prevent_crossings=True,
    )

    # Record the post-adjustment label locations. This is presentation metadata only.
    audit_rows = []
    for row, text in zip(df.itertuples(index=False), texts):
        label_x, label_y = text.get_position()
        audit_rows.append({
            "stem_key": row.stem_key,
            "pca_1": row.pca_1,
            "pca_2": row.pca_2,
            "display_label_pca_1": label_x,
            "display_label_pca_2": label_y,
            "cluster": row.cluster,
        })
    pd.DataFrame(audit_rows).to_csv(LABEL_AUDIT_PATH, index=False)

    ax.set_title(
        "Exploratory contextual-embedding map of candidate Greek stem families",
        fontsize=16.8,
        weight="bold",
        pad=14,
    )
    ax.set_xlabel("PCA 1 (21.9% variance)", fontsize=12)
    ax.set_ylabel("PCA 2 (14.7% variance)", fontsize=12)
    ax.grid(True, color="#D1D5DB", linewidth=0.55, alpha=0.65, zorder=0)
    ax.legend(
        title="Exploratory display grouping",
        loc="upper left",
        frameon=True,
        facecolor="white",
        edgecolor="#9CA3AF",
        fontsize=9.5,
        title_fontsize=9.5,
    )
    ax.text(
        0.015,
        0.015,
        "Each point is a mean of literal candidate-verse embeddings.\n"
        "Only annotation positions changed from the prior figure; coordinates and clusters are unchanged.\n"
        "Clusters are exploratory and do not establish an epithet, referent, or lexical relationship.",
        transform=ax.transAxes,
        fontsize=8.8,
        va="bottom",
        bbox={"facecolor": "white", "alpha": 0.94, "edgecolor": "#9CA3AF", "boxstyle": "round,pad=0.35"},
        zorder=6,
    )
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {FIGURE_PATH}")
    print(f"Wrote {LABEL_AUDIT_PATH}")
    if BACKUP_PATH.exists():
        print(f"Preserved {BACKUP_PATH}")


if __name__ == "__main__":
    main()
