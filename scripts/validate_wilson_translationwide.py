#!/usr/bin/env python3
"""Validate numerical integrity of the translation-wide Wilson comparison.

This script validates only alignment, counts, and recomputation of the published
fixed-vector descriptive metrics. It does not validate Greek semantics, translation
quality, authorial intent, or the annotation labels.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "manuscript" / "analysis"


def main() -> None:
    inventory = pd.read_csv(DATA / "polytropon_seed_annotations.csv")
    vectors = np.load(DATA / "english_rendering_embeddings.npy")
    metrics = pd.read_csv(OUT / "wilson_translationwide_outlier_metrics.csv")
    pairs = pd.read_csv(OUT / "wilson_translationwide_pairwise_cosines.csv")
    summary = json.loads((OUT / "wilson_translationwide_summary.json").read_text(encoding="utf-8"))

    failures: list[str] = []
    n = len(inventory)
    if n != 12:
        failures.append(f"expected_12_inventory_rows_got_{n}")
    if vectors.shape[0] != n:
        failures.append("embedding_row_count_mismatch")
    if vectors.ndim != 2 or np.isnan(vectors).any():
        failures.append("invalid_or_nan_embedding_matrix")
    if list(metrics["translation_id"]) != list(inventory["translation_id"]):
        failures.append("metric_row_order_or_translation_ids_mismatch")
    if len(pairs) != n * (n - 1) // 2:
        failures.append("pairwise_row_count_mismatch")
    if pairs["cosine_similarity"].isna().any():
        failures.append("pairwise_cosines_contain_nan")

    unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosine = unit @ unit.T
    np.fill_diagonal(cosine, np.nan)
    recomputed_means = np.nanmean(cosine, axis=1)
    if not np.allclose(metrics["mean_cosine_to_other_11"].to_numpy(), recomputed_means, atol=1e-10):
        failures.append("published_mean_cosines_do_not_match_recomputation")

    w_idx = int(np.where(inventory["translation_id"].eq("Wilson"))[0][0])
    w_row = metrics.loc[metrics["translation_id"].eq("Wilson")]
    if len(w_row) != 1:
        failures.append("missing_or_duplicate_wilson_row")
    else:
        w_row = w_row.iloc[0]
        if not np.isclose(float(w_row["mean_cosine_to_other_11"]), recomputed_means[w_idx], atol=1e-10):
            failures.append("wilson_metric_mismatch")
        if not np.isclose(float(summary["wilson_mean_cosine_to_other_11"]), recomputed_means[w_idx], atol=1e-10):
            failures.append("wilson_summary_mismatch")

    report = {
        "scope": "Numerical integrity only; not semantic or literary validation.",
        "passed": not failures,
        "failures": failures,
        "counts": {
            "translation_rows": n,
            "embedding_shape": list(vectors.shape),
            "pairwise_rows": len(pairs),
        },
    }
    (OUT / "wilson_translationwide_integrity_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
