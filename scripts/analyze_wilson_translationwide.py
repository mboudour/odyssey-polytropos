#!/usr/bin/env python3
"""Describe Wilson's rendering within the supplied 12-rendering embedding set.

This script does not measure translation accuracy, semantic equivalence, authorial
intention, or reception. It calculates reproducible descriptive properties of a
fixed all-MiniLM-L6-v2 embedding representation for the pre-extracted spans in
``data/polytropon_seed_annotations.csv``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "manuscript" / "analysis"
OUT.mkdir(parents=True, exist_ok=True)

INVENTORY_PATH = DATA / "polytropon_seed_annotations.csv"
EMBEDDINGS_PATH = DATA / "english_rendering_embeddings.npy"


def rank_desc(values: np.ndarray) -> np.ndarray:
    """Return 1-based descending ranks, breaking ties by stable index order."""
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(values), dtype=int)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def main() -> None:
    inventory = pd.read_csv(INVENTORY_PATH)
    vectors = np.load(EMBEDDINGS_PATH)

    if len(inventory) != len(vectors):
        raise ValueError(
            f"Inventory has {len(inventory)} rows but embedding matrix has {len(vectors)} rows."
        )
    if inventory["translation_id"].duplicated().any():
        raise ValueError("Each translation_id must occur exactly once.")

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Embedding matrix contains an all-zero row.")
    unit = vectors / norms
    cosine = unit @ unit.T
    np.fill_diagonal(cosine, np.nan)

    # Mean proximity to every other translation, and distance to a normalized
    # leave-one-out centroid. Both are descriptive statistics, not tests.
    mean_to_others = np.nanmean(cosine, axis=1)
    centroid_similarity = []
    for i in range(len(unit)):
        loo = np.mean(np.delete(unit, i, axis=0), axis=0)
        loo = loo / np.linalg.norm(loo)
        centroid_similarity.append(float(unit[i] @ loo))
    centroid_similarity = np.asarray(centroid_similarity)

    mult_mask = inventory["semantic_labels"].fillna("").str.contains(
        r"(?:^|\|)MULT(?:\||$)", regex=True
    ).to_numpy()
    direct_turn_mask = inventory["semantic_labels"].fillna("").str.contains(
        r"(?:^|\|)TURN(?:\||$)", regex=True
    ).to_numpy()

    rows = []
    for i, rec in inventory.iterrows():
        other_mult = mult_mask.copy()
        other_mult[i] = False
        other_nonmult = (~mult_mask).copy()
        other_nonmult[i] = False
        # The measures are undefined only if no eligible comparison exists.
        mean_mult = float(np.nanmean(cosine[i, other_mult])) if other_mult.any() else np.nan
        mean_nonmult = float(np.nanmean(cosine[i, other_nonmult])) if other_nonmult.any() else np.nan
        nearest_idx = int(np.nanargmax(cosine[i]))
        rows.append(
            {
                "translation_id": rec["translation_id"],
                "english_span": rec["english_span"],
                "semantic_labels": rec["semantic_labels"],
                "mean_cosine_to_other_11": float(mean_to_others[i]),
                "mean_cosine_rank_descending_1_highest": int(rank_desc(mean_to_others)[i]),
                "cosine_to_leave_one_out_centroid": float(centroid_similarity[i]),
                "centroid_similarity_rank_descending_1_highest": int(rank_desc(centroid_similarity)[i]),
                "nearest_translation_id": inventory.iloc[nearest_idx]["translation_id"],
                "nearest_english_span": inventory.iloc[nearest_idx]["english_span"],
                "nearest_cosine": float(cosine[i, nearest_idx]),
                "mean_cosine_to_MULT_label_group": mean_mult,
                "mean_cosine_to_non_MULT_label_group": mean_nonmult,
                "mean_difference_MULT_minus_non_MULT": mean_mult - mean_nonmult,
                "has_MULT_label": bool(mult_mask[i]),
                "has_TURN_label": bool(direct_turn_mask[i]),
                "contains_literal_complicated": "complicated" in str(rec["english_span"]).lower(),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "wilson_translationwide_outlier_metrics.csv", index=False)

    # Full symmetric matrix supports independent inspection of each pair.
    pairwise = []
    for i in range(len(inventory)):
        for j in range(i + 1, len(inventory)):
            pairwise.append(
                {
                    "translation_a": inventory.iloc[i]["translation_id"],
                    "span_a": inventory.iloc[i]["english_span"],
                    "translation_b": inventory.iloc[j]["translation_id"],
                    "span_b": inventory.iloc[j]["english_span"],
                    "cosine_similarity": float(cosine[i, j]),
                }
            )
    pd.DataFrame(pairwise).to_csv(OUT / "wilson_translationwide_pairwise_cosines.csv", index=False)

    w = summary.loc[summary["translation_id"].eq("Wilson")]
    if len(w) != 1:
        raise ValueError("Exactly one Wilson row is required.")
    w = w.iloc[0]

    rank_from_low = int(rank_desc(-mean_to_others)[inventory.index[inventory["translation_id"].eq("Wilson")][0]])
    centroid_rank_from_low = int(
        rank_desc(-centroid_similarity)[inventory.index[inventory["translation_id"].eq("Wilson")][0]]
    )
    literal_count = int(summary["contains_literal_complicated"].sum())
    n = len(summary)

    report = {
        "analysis_scope": (
            "Descriptive comparison of fixed sentence-embedding vectors for twelve pre-extracted "
            "English spans at Odyssey 1.1. No result here establishes translational adequacy, "
            "Homeric lexical meaning, authorial intention, or reader response."
        ),
        "embedding_input": "english_rendering_embeddings.npy",
        "inventory_input": "polytropon_seed_annotations.csv",
        "model_recorded_in_prior_workflow": "sentence-transformers/all-MiniLM-L6-v2",
        "n_renderings": n,
        "wilson_span": w["english_span"],
        "wilson_mean_cosine_to_other_11": float(w["mean_cosine_to_other_11"]),
        "wilson_rank_from_lowest_mean_cosine": rank_from_low,
        "wilson_cosine_to_leave_one_out_centroid": float(w["cosine_to_leave_one_out_centroid"]),
        "wilson_rank_from_lowest_centroid_similarity": centroid_rank_from_low,
        "wilson_nearest_neighbor": w["nearest_translation_id"],
        "wilson_nearest_neighbor_cosine": float(w["nearest_cosine"]),
        "wilson_mean_cosine_to_MULT_label_group": float(w["mean_cosine_to_MULT_label_group"]),
        "wilson_mean_cosine_to_non_MULT_label_group": float(w["mean_cosine_to_non_MULT_label_group"]),
        "wilson_MULT_minus_non_MULT": float(w["mean_difference_MULT_minus_non_MULT"]),
        "literal_complicated_count_among_12": literal_count,
        "literal_complicated_interpretation": (
            "The exact English lexical item 'complicated' appears in Wilson alone among the twelve "
            "pre-extracted spans. This is a corpus fact about the supplied inventory, not a semantic verdict."
        ),
    }
    with (OUT / "wilson_translationwide_summary.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = [
        "# Translation-wide descriptive profile of Wilson’s `complicated`\n",
        "## Scope and warning\n",
        report["analysis_scope"] + "\n",
        "## Reproducible results\n",
        f"Across the {n} supplied spans, Wilson’s `{w['english_span']}` has mean cosine similarity "
        f"{w['mean_cosine_to_other_11']:.4f} to the other eleven. It ranks {rank_from_low} of {n} "
        "when rankings run from lowest to highest mean proximity. Its cosine similarity to the normalized "
        f"leave-one-out centroid is {w['cosine_to_leave_one_out_centroid']:.4f}, ranking "
        f"{centroid_rank_from_low} of {n} from lowest to highest. Its nearest individual neighbor is "
        f"{w['nearest_translation_id']} ({w['nearest_cosine']:.4f}).\n",
        "The exact token `complicated` occurs in Wilson alone among the twelve supplied spans. This lexical "
        "fact should not be inflated into an assertion that Wilson alone captures or misses Homeric meaning.\n",
        "## Label-stratified comparison\n",
        "Using only the pre-existing, provisional annotation labels, Wilson’s mean proximity to the seven spans "
        f"carrying `MULT` is {w['mean_cosine_to_MULT_label_group']:.4f}; its mean proximity to the four other "
        f"non-`MULT` comparison spans is {w['mean_cosine_to_non_MULT_label_group']:.4f}. The difference "
        f"(`MULT` minus non-`MULT`) is {w['mean_difference_MULT_minus_non_MULT']:.4f}. Because the labels and "
        "span boundaries are provisional, this is an audit-friendly descriptive contrast rather than a test of "
        "translation semantics.\n",
        "## Files\n",
        "`wilson_translationwide_outlier_metrics.csv` contains one row per translation; "
        "`wilson_translationwide_pairwise_cosines.csv` contains all 66 unordered pairwise comparisons; and "
        "`wilson_translationwide_summary.json` stores the reported values.\n",
    ]
    (OUT / "wilson_translationwide_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
