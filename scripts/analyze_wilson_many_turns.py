#!/usr/bin/env python3
"""Compute a descriptive, reviewer-free comparison of Wilson's “complicated”.

The script does not re-embed text, classify translations, or make a philological
judgment. It reuses the validated 12 × 384 English embedding matrix already bundled
in project1/data and writes transparent pairwise, anchor-summary, and provisional-label
outputs for the manuscript.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]
DATA = PROJECT / "data"
OUT = PROJECT / "manuscript" / "analysis"

MAP_PATH = DATA / "english_rendering_embedding_map.csv"
EMB_PATH = DATA / "english_rendering_embeddings.npy"

WILSON_ID = "E012"
TURN_ANCHOR_IDS = ("E005", "E007", "E011")  # Fagles, Lattimore, Verity


def cosine_matrix(vectors: np.ndarray) -> np.ndarray:
    """Return a full cosine-similarity matrix without external model calls."""
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("Embedding matrix contains a zero-norm vector.")
    normalized = vectors / norms[:, None]
    return normalized @ normalized.T


def label_set(value: str) -> set[str]:
    return {item for item in str(value).split("|") if item}


def jaccard(a: set[str], b: set[str]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for path in (MAP_PATH, EMB_PATH):
        if not path.exists():
            raise FileNotFoundError(path)

    mapping = pd.read_csv(MAP_PATH, dtype=str, keep_default_na=False)
    vectors = np.load(EMB_PATH)
    required = {"rendering_id", "translation_id", "english_span", "semantic_labels"}
    missing = required.difference(mapping.columns)
    if missing:
        raise ValueError(f"Missing required map columns: {sorted(missing)}")
    if len(mapping) != len(vectors):
        raise ValueError(
            f"Map/vector row mismatch: {len(mapping)} map rows, {len(vectors)} vectors"
        )
    if mapping["rendering_id"].duplicated().any():
        raise ValueError("Rendering IDs must be unique.")
    if len(mapping) != 12 or vectors.shape[1] != 384:
        raise ValueError(
            "Unexpected input dimensions; expected the validated 12 × 384 English matrix."
        )

    id_to_index = {row.rendering_id: index for index, row in mapping.iterrows()}
    expected = {WILSON_ID, *TURN_ANCHOR_IDS}
    absent = expected.difference(id_to_index)
    if absent:
        raise ValueError(f"Missing focal rendering IDs: {sorted(absent)}")

    cosine = cosine_matrix(vectors)
    wilson_index = id_to_index[WILSON_ID]
    anchor_indices = [id_to_index[item] for item in TURN_ANCHOR_IDS]

    pairwise_rows: list[dict[str, object]] = []
    wilson = mapping.iloc[wilson_index]
    for other_index, other in mapping.iterrows():
        if other_index == wilson_index:
            continue
        pairwise_rows.append(
            {
                "query_rendering_id": WILSON_ID,
                "query_translation": wilson["translation_id"],
                "query_span": wilson["english_span"],
                "comparison_rendering_id": other["rendering_id"],
                "comparison_translation": other["translation_id"],
                "comparison_span": other["english_span"],
                "is_explicit_turn_phrase_anchor": other["rendering_id"] in TURN_ANCHOR_IDS,
                "cosine_similarity": float(cosine[wilson_index, other_index]),
            }
        )
    pairwise = pd.DataFrame(pairwise_rows).sort_values(
        "cosine_similarity", ascending=False, ignore_index=True
    )
    pairwise.insert(0, "rank", np.arange(1, len(pairwise) + 1))
    pairwise.to_csv(OUT / "wilson_many_turns_pairwise_cosines.csv", index=False)

    turn_values = cosine[wilson_index, anchor_indices]
    nonanchor_indices = [
        index
        for index in range(len(mapping))
        if index not in {wilson_index, *anchor_indices}
    ]
    nonanchor_values = cosine[wilson_index, nonanchor_indices]
    internal_values = [
        cosine[anchor_indices[i], anchor_indices[j]]
        for i in range(len(anchor_indices))
        for j in range(i + 1, len(anchor_indices))
    ]

    summary = pd.DataFrame(
        [
            {
                "metric": "Wilson mean cosine to explicit turn-phrase anchors",
                "value": float(np.mean(turn_values)),
                "n_pairs": len(turn_values),
                "interpretation": "Descriptive mean similarity to Fagles, Lattimore, and Verity; the anchor choice follows literal English phrasing, not the provisional codes.",
            },
            {
                "metric": "Wilson mean cosine to other non-anchor renderings",
                "value": float(np.mean(nonanchor_values)),
                "n_pairs": len(nonanchor_values),
                "interpretation": "Descriptive mean similarity to the remaining eight non-anchor renderings.",
            },
            {
                "metric": "Wilson anchor-minus-non-anchor contrast",
                "value": float(np.mean(turn_values) - np.mean(nonanchor_values)),
                "n_pairs": len(turn_values) + len(nonanchor_values),
                "interpretation": "A within-set descriptive contrast only; it is not a population estimate or significance test.",
            },
            {
                "metric": "Internal mean cosine of explicit turn-phrase anchors",
                "value": float(np.mean(internal_values)),
                "n_pairs": len(internal_values),
                "interpretation": "The cohesion of Fagles, Lattimore, and Verity under the same encoder; it is not a semantic equivalence score.",
            },
        ]
    )
    summary.to_csv(OUT / "wilson_many_turns_anchor_summary.csv", index=False)

    wilson_labels = label_set(wilson["semantic_labels"])
    label_rows: list[dict[str, object]] = []
    for _, other in mapping.iterrows():
        if other["rendering_id"] == WILSON_ID:
            continue
        other_labels = label_set(other["semantic_labels"])
        label_rows.append(
            {
                "query_rendering_id": WILSON_ID,
                "comparison_rendering_id": other["rendering_id"],
                "comparison_translation": other["translation_id"],
                "query_provisional_labels": "|".join(sorted(wilson_labels)),
                "comparison_provisional_labels": "|".join(sorted(other_labels)),
                "shared_provisional_labels": "|".join(sorted(wilson_labels & other_labels)),
                "jaccard_overlap": jaccard(wilson_labels, other_labels),
                "is_explicit_turn_phrase_anchor": other["rendering_id"] in TURN_ANCHOR_IDS,
            }
        )
    labels = pd.DataFrame(label_rows).sort_values(
        ["jaccard_overlap", "comparison_translation"], ascending=[False, True], ignore_index=True
    )
    labels.to_csv(OUT / "wilson_many_turns_label_overlap.csv", index=False)

    metadata = {
        "scope": "Reviewer-free descriptive comparison of twelve pre-extracted English spans aligned to Odyssey 1.1.",
        "inputs": {
            "map": MAP_PATH.name,
            "embedding_matrix": EMB_PATH.name,
            "n_renderings": int(len(mapping)),
            "embedding_shape": [int(vectors.shape[0]), int(vectors.shape[1])],
        },
        "focal_rendering": {
            "rendering_id": WILSON_ID,
            "translation": wilson["translation_id"],
            "span": wilson["english_span"],
        },
        "explicit_turn_phrase_anchors": mapping.loc[
            mapping["rendering_id"].isin(TURN_ANCHOR_IDS),
            ["rendering_id", "translation_id", "english_span"],
        ].to_dict(orient="records"),
        "limitations": [
            "The embeddings describe representation-specific cosine proximity, not lexical equivalence or translation adequacy.",
            "The twelve renderings are a curated microcorpus, not a probability sample; no inferential test is reported.",
            "The supplied annotation codes are provisional and are reported only as transparent inherited metadata.",
            "This English-line analysis does not test the poem-wide Greek contextual-centroid analysis directly.",
        ],
    }
    (OUT / "wilson_many_turns_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    report = [
        "# Wilson-Centered Supplementary Comparison",
        "",
        "This report reuses the validated 12 × 384 English embedding matrix. It does not re-embed text, assess translation correctness, or infer semantic equivalence.",
        "",
        "## Anchor summary",
        "",
        summary.to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Wilson’s nearest supplied spans",
        "",
        pairwise[["rank", "comparison_translation", "comparison_span", "is_explicit_turn_phrase_anchor", "cosine_similarity"]]
        .head(11)
        .to_markdown(index=False, floatfmt=".4f"),
        "",
        "## Interpretation boundary",
        "",
        "The anchor-minus-non-anchor contrast is a descriptive property of this one 12-item configuration under one sentence encoder. It neither proves that *πολύτροπος* means “complicated” nor establishes the correctness, intention, or historical reception of any translation.",
    ]
    (OUT / "wilson_many_turns_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")

    print(json.dumps({"status": "PASS", "summary": summary.to_dict(orient="records")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
