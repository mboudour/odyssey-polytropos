#!/usr/bin/env python3
"""Validate literal evidence and numerical dimensions in exploratory embedding outputs.

This validator makes no philological or semantic judgement. It checks only whether the
published evidence records still point to literal source lines and whether output arrays
are dimensionally consistent with their metadata tables.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "embedding_exploration"
SOURCE = ROOT / "source_replacement" / "Homer_Odyssey_Ancient_Greek_Perseus.txt"
GREEK_META = OUT / "greek_candidate_embedding_metadata.csv"
GREEK_EMB = OUT / "greek_candidate_embeddings.npy"
STEM_MAP = OUT / "greek_stem_centroid_map.csv"
STEM_EMB = OUT / "greek_stem_centroid_embeddings.npy"
ENGLISH_MAP = OUT / "english_rendering_embedding_map.csv"
ENGLISH_EMB = OUT / "english_rendering_embeddings.npy"
REPORT = OUT / "embedding_output_integrity_report.json"
SUMMARY = OUT / "embedding_output_integrity_summary.md"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def norm(value: str) -> str:
    return re.sub(r"\s+", " ", str(value).strip())


def source_map() -> dict[str, str]:
    results: dict[str, str] = {}
    with SOURCE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n")
            if "\t" not in line:
                continue
            locus, verse = line.split("\t", 1)
            if re.fullmatch(r"\d+\.\d+", locus):
                results[locus] = verse
    return results


def assert_condition(condition: bool, label: str, failures: list[str]) -> None:
    if not condition:
        failures.append(label)


def main() -> None:
    for path in (SOURCE, GREEK_META, GREEK_EMB, STEM_MAP, STEM_EMB, ENGLISH_MAP, ENGLISH_EMB):
        if not path.exists():
            raise FileNotFoundError(path)

    source = source_map()
    greek = pd.read_csv(GREEK_META, dtype=str, keep_default_na=False)
    stem_map = pd.read_csv(STEM_MAP, dtype=str, keep_default_na=False)
    english = pd.read_csv(ENGLISH_MAP, dtype=str, keep_default_na=False)
    greek_vectors = np.load(GREEK_EMB)
    stem_vectors = np.load(STEM_EMB)
    english_vectors = np.load(ENGLISH_EMB)
    failures: list[str] = []

    expected_cols = {"candidate_id", "stem_key", "book_line", "exact_surface_form", "complete_source_verse", "canonical_status"}
    assert_condition(expected_cols.issubset(greek.columns), "missing_required_greek_metadata_columns", failures)
    assert_condition(len(greek) == greek_vectors.shape[0], "greek_metadata_row_count_differs_from_embedding_rows", failures)
    assert_condition(len(stem_map) == stem_vectors.shape[0], "stem_map_row_count_differs_from_embedding_rows", failures)
    assert_condition(len(english) == english_vectors.shape[0], "english_map_row_count_differs_from_embedding_rows", failures)
    assert_condition(not np.isnan(greek_vectors).any(), "greek_embeddings_contain_nan", failures)
    assert_condition(not np.isnan(stem_vectors).any(), "stem_embeddings_contain_nan", failures)
    assert_condition(not np.isnan(english_vectors).any(), "english_embeddings_contain_nan", failures)

    bad_locus: list[str] = []
    bad_verse: list[str] = []
    bad_surface: list[str] = []
    non_exact: list[str] = []
    for _, row in greek.iterrows():
        candidate = row["candidate_id"]
        locus = row["book_line"]
        verse = row["complete_source_verse"]
        surface = row["exact_surface_form"]
        if not row["canonical_status"].startswith("EXACT"):
            non_exact.append(candidate)
        if locus not in source:
            bad_locus.append(candidate)
            continue
        if norm(source[locus]) != norm(verse):
            bad_verse.append(candidate)
        if surface not in verse:
            bad_surface.append(candidate)

    assert_condition(not bad_locus, "some_candidate_loci_not_found_in_source", failures)
    assert_condition(not bad_verse, "some_candidate_verses_do_not_literal_match_source", failures)
    assert_condition(not bad_surface, "some_candidate_surface_forms_not_found_in_stored_verse", failures)
    assert_condition(not non_exact, "some_candidate_loci_are_not_exactly_resolved", failures)
    assert_condition(greek["candidate_id"].is_unique, "duplicate_candidate_ids", failures)
    assert_condition(english["rendering_id"].is_unique, "duplicate_rendering_ids", failures)

    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Computational integrity only; no lexical, morphological, referential, or semantic validation.",
        "source_sha256": sha256(SOURCE),
        "counts": {
            "source_verse_rows": len(source),
            "greek_candidate_metadata_rows": int(len(greek)),
            "greek_embedding_shape": list(greek_vectors.shape),
            "stem_rows": int(len(stem_map)),
            "stem_embedding_shape": list(stem_vectors.shape),
            "english_rendering_rows": int(len(english)),
            "english_embedding_shape": list(english_vectors.shape),
        },
        "literal_evidence_checks": {
            "candidate_loci_missing_from_source": bad_locus,
            "candidate_verses_not_matching_source": bad_verse,
            "candidate_surface_forms_not_in_stored_verse": bad_surface,
            "non_exact_canonical_statuses": non_exact,
        },
        "passed": not failures,
        "failures": failures,
        "output_hashes": {str(path.name): sha256(path) for path in [GREEK_META, GREEK_EMB, STEM_MAP, STEM_EMB, ENGLISH_MAP, ENGLISH_EMB]},
        "limitations": [
            "A literal evidence pass does not establish a correct lemma, stem, morphology, referent, epithet status, or translation.",
            "Embedding similarity and clustering remain exploratory and reviewer-free.",
            "This validator confirms that each published candidate row is anchored to the source text under the recorded locus."
        ],
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Embedding Output Integrity Summary",
        "",
        f"**Status:** {'PASS' if report['passed'] else 'FAIL'}",
        "",
        "This report checks literal source alignment and numerical output dimensions only. It makes no philological, morphological, referential, or semantic claim.",
        "",
        "| Check | Result |",
        "|---|---:|",
        f"| Greek candidate rows / embedding rows | {len(greek)} / {greek_vectors.shape[0]} |",
        f"| Greek candidate embedding dimension | {greek_vectors.shape[1]} |",
        f"| Stem centroids / embedding rows | {len(stem_map)} / {stem_vectors.shape[0]} |",
        f"| English renderings / embedding rows | {len(english)} / {english_vectors.shape[0]} |",
        f"| Source-locus mismatches | {len(bad_locus)} |",
        f"| Source-verse mismatches | {len(bad_verse)} |",
        f"| Surface-not-in-verse mismatches | {len(bad_surface)} |",
        f"| Non-exact locus statuses | {len(non_exact)} |",
        "",
        "## Limitations",
        "",
        "The pass validates records and arrays—not lexical analysis or literary interpretation. All candidate descriptions remain exploratory unless independently reviewed.",
    ]
    SUMMARY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"passed": report["passed"], "failures": failures, "counts": report["counts"]}, ensure_ascii=False))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
