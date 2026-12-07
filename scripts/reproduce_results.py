#!/usr/bin/env python3
"""Reproduce every number reported in the revised article from the stored embeddings.

No model download is needed. Run from the repository root:
    python3 scripts/reproduce_results.py

Inputs
  data/fifteen_spans.csv                       spans in versions A, B, C
  data/fifteen_span_embeddings_{A,B,C}.npy     384-d embeddings, rows in the order of fifteen_spans.csv
  data/english_rendering_embeddings.npy        the twelve spans of the first extraction
  embedding_exploration/greek_candidate_embeddings.npy, greek_candidate_embedding_metadata.csv,
  embedding_exploration/greek_stem_centroid_embeddings.npy, greek_stem_centroid_map.csv

Outputs (manuscript/analysis/ and data/)
  reproduced_numbers.json                      all values quoted in the text and tables
  english_pairwise_cosines_C.csv               the full 105-pair table for the main version
  greek_centroid_pairwise_cosines.csv          all 91 pairs of Greek family centroids
  wilson_many_turns_pairwise_cosines_C.csv, wilson_many_turns_anchor_summary_C.csv,
  wilson_translationwide_outlier_metrics_C.csv inputs to Figures 2 and 3
  data/english_rendering_pca_C.csv             input to Figures 1 and 3
"""
import csv
import itertools
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

ROOT = Path(__file__).resolve().parents[1]
DATA, ANALYSIS, GREEK = ROOT / "data", ROOT / "manuscript" / "analysis", ROOT / "embedding_exploration"
ANCHORS = {"Lattimore", "Fagles", "Verity"}
PATH = ["Lattimore", "Verity", "Fagles", "Chapman"]
CAPACITY = ["Rieu", "Butler", "Lombardo", "Lawrence", "Butcher"]
CODES = {"Butcher": "ADAPT", "Butler": "ING|EXP", "Chapman": "MULT|WIS", "Cowper": "ING|MULT|WIS",
         "Fagles": "MULT|TURN|COMP", "Fitzgerald": "MULT|EXP", "Lattimore": "MULT", "Lombardo": "ING|EXP",
         "Pope": "WIS|MULT", "Rieu": "ING", "Verity": "MULT|TURN", "Wilson": "COMP", "Murray": "MULT|ING",
         "Lawrence": "MULT", "Mandelbaum": "MULT|ING"}


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def words(t):
    return set(re.findall(r"[a-z']+", t.lower()))


def cluster(X):
    sil = {k: float(silhouette_score(X, AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average")
                                     .fit_predict(X), metric="cosine")) for k in range(2, 7)}
    k = max(sil, key=sil.get)
    lab = AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average").fit_predict(X)
    return k, sil, lab


def english(version, names, spans):
    X = unit(np.load(DATA / f"fifteen_span_embeddings_{version}.npy"))
    C = X @ X.T
    n = len(names)
    W = names.index("Wilson")
    w = {names[j]: C[W, j] for j in range(n) if j != W}
    mean_other = {names[i]: (C[i].sum() - 1) / (n - 1) for i in range(n)}
    loo = {}
    for i in range(n):
        cen = X[[j for j in range(n) if j != i]].mean(0)
        loo[names[i]] = float(X[i] @ cen / np.linalg.norm(cen))
    rank = lambda d: sorted(d, key=d.get).index("Wilson") + 1
    am = np.mean([w[a] for a in ANCHORS]); om = np.mean([v for k, v in w.items() if k not in ANCHORS])
    a4 = ANCHORS | {"Chapman"}
    am4 = np.mean([w[a] for a in a4]); om4 = np.mean([v for k, v in w.items() if k not in a4])
    others = [k for k in names if k != "Wilson"]
    triples = [np.mean([w[a] for a in t]) - np.mean([w[b] for b in others if b not in t])
               for t in itertools.combinations(others, 3)]
    pairs, jac, dlen = [], [], []
    for i, j in itertools.combinations(range(n), 2):
        a, b = words(spans[i]), words(spans[j])
        pairs.append(C[i, j]); jac.append(len(a & b) / len(a | b))
        dlen.append(abs(len(spans[i].split()) - len(spans[j].split())))
    grp = lambda g: float(np.mean([C[names.index(a), names.index(b)] for a, b in itertools.combinations(g, 2)]))
    pca = PCA(2).fit(X)
    k, sil, lab = cluster(X)
    mult = [w[k_] for k_, c in CODES.items() if k_ != "Wilson" and "MULT" in c.split("|")]
    nonmult = [w[k_] for k_, c in CODES.items() if k_ != "Wilson" and "MULT" not in c.split("|")]
    top = sorted(((C[i, j], names[i], names[j]) for i, j in itertools.combinations(range(n), 2)), reverse=True)[:5]
    res = {
        "wilson_mean_to_others": mean_other["Wilson"], "wilson_rank_mean_from_lowest": rank(mean_other),
        "wilson_loo_centroid": loo["Wilson"], "wilson_rank_loo_from_lowest": rank(loo),
        "wilson_profile": sorted(((k_, float(v)) for k_, v in w.items()), key=lambda t: -t[1]),
        "anchor_mean": am, "other_mean": om, "anchor_contrast": am - om,
        "anchor_internal_mean": grp(sorted(ANCHORS)),
        "chapman_as_fourth_anchor": [am4, om4, am4 - om4],
        "share_of_364_triples_with_contrast_at_least_anchor": float(np.mean(np.array(triples) >= am - om - 1e-12)),
        "mult_mean": float(np.mean(mult)), "nonmult_mean": float(np.mean(nonmult)), "n_mult": len(mult),
        "corr_cosine_jaccard": float(np.corrcoef(pairs, jac)[0, 1]),
        "corr_cosine_length_difference": float(np.corrcoef(pairs, dlen)[0, 1]),
        "path_group_internal": grp(PATH), "capacity_group_internal": grp(CAPACITY),
        "wilson_to_path": float(np.mean([w[a] for a in PATH])),
        "wilson_to_capacity": float(np.mean([w[a] for a in CAPACITY])),
        "pca_variance": [float(v) for v in pca.explained_variance_ratio_],
        "silhouette": sil, "k": k, "clusters": {names[i]: int(lab[i]) for i in range(n)},
        "top_pairs": [[a, b, float(c)] for c, a, b in top],
    }
    return res, C, pca.transform(X), mean_other


def main():
    rows = list(csv.DictReader(open(DATA / "fifteen_spans.csv", encoding="utf-8")))
    names = [r["translation_id"] for r in rows]
    col = {"A": "span_A_submitted_form", "B": "span_B_no_head_noun", "C": "span_C_head_noun_throughout"}
    out = {}
    for v in "ABC":
        res, C, P, mean_other = english(v, names, [r[col[v]] for r in rows])
        out["english_" + v] = res
        if v == "C":
            with open(ANALYSIS / "english_pairwise_cosines_C.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f); wr.writerow(["span_a", "span_b", "cosine"])
                for i, j in itertools.combinations(range(len(names)), 2):
                    wr.writerow([names[i], names[j], round(float(C[i, j]), 6)])
            with open(DATA / "english_rendering_pca_C.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f); wr.writerow(["translation_id", "english_span", "pca_1", "pca_2"])
                for r, p in zip(rows, P):
                    wr.writerow([r["translation_id"], r[col["C"]], round(float(p[0]), 6), round(float(p[1]), 6)])
            with open(ANALYSIS / "wilson_many_turns_pairwise_cosines_C.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f)
                wr.writerow(["rank", "comparison_translation", "comparison_span", "is_explicit_turn_phrase_anchor", "cosine_similarity"])
                span = {r["translation_id"]: r[col["C"]] for r in rows}
                for k, (name, c) in enumerate(res["wilson_profile"], 1):
                    wr.writerow([k, name, span[name], name in ANCHORS, round(c, 6)])
            with open(ANALYSIS / "wilson_many_turns_anchor_summary_C.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f); wr.writerow(["metric", "value", "n_pairs"])
                wr.writerow(["Wilson mean cosine to explicit turn-phrase anchors", round(res["anchor_mean"], 6), 3])
                wr.writerow(["Wilson mean cosine to other non-anchor renderings", round(res["other_mean"], 6), 11])
                wr.writerow(["Internal mean cosine of anchors", round(res["anchor_internal_mean"], 6), 3])
            with open(ANALYSIS / "wilson_translationwide_outlier_metrics_C.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.writer(f); wr.writerow(["translation_id", "mean_cosine_to_others"])
                for k in sorted(mean_other, key=mean_other.get):
                    wr.writerow([k, round(float(mean_other[k]), 6)])

    # Twelve spans of the first extraction (Table 5 note)
    X12 = unit(np.load(DATA / "english_rendering_embeddings.npy"))
    ids12 = ["Butcher", "Butler", "Chapman", "Cowper", "Fagles", "Fitzgerald", "Lattimore", "Lombardo",
             "Pope", "Rieu", "Verity", "Wilson"]
    w12 = dict(zip(ids12, X12 @ X12[ids12.index("Wilson")]))
    a12 = np.mean([w12[a] for a in ANCHORS]); o12 = np.mean([w12[k] for k in ids12 if k not in ANCHORS | {"Wilson"}])
    out["english_first_extraction_12"] = {"anchor_mean": a12, "other_mean": o12, "anchor_contrast": a12 - o12}
    # The same twelve translations with head nouns treated consistently (version C)
    C15 = unit(np.load(DATA / "fifteen_span_embeddings_C.npy"))
    names15 = [r["translation_id"] for r in rows]
    c12 = dict(zip(names15, C15 @ C15[names15.index("Wilson")]))
    ac = np.mean([c12[a] for a in ANCHORS]); oc = np.mean([c12[k] for k in ids12 if k not in ANCHORS | {"Wilson"}])
    out["english_C_twelve_translations"] = {"anchor_mean": ac, "other_mean": oc, "anchor_contrast": ac - oc}

    # Greek
    meta = list(csv.DictReader(open(GREEK / "greek_candidate_embedding_metadata.csv", encoding="utf-8")))
    fam = [r["stem_key"] for r in csv.DictReader(open(GREEK / "greek_stem_centroid_map.csv", encoding="utf-8"))]
    V = unit(np.load(GREEK / "greek_candidate_embeddings.npy"))
    G_raw = np.load(GREEK / "greek_stem_centroid_embeddings.npy")
    G = unit(G_raw)
    S = G @ G.T
    iu = np.triu_indices(len(fam), 1)
    t = fam.index("πολυτροπ-")
    neigh = sorted(((fam[j], float(S[t, j])) for j in range(len(fam)) if j != t), key=lambda x: -x[1])
    with open(ANALYSIS / "greek_centroid_pairwise_cosines.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f); wr.writerow(["family_a", "family_b", "cosine"])
        for i, j in zip(*iu):
            wr.writerow([fam[i], fam[j], round(float(S[i, j]), 6)])
    keys = [r["stem_key"] for r in meta]
    T = V @ V.T
    vi = np.triu_indices(len(meta), 1)
    between = np.array([keys[i] != keys[j] for i, j in zip(*vi)])
    pt = [i for i, k in enumerate(keys) if k == "πολυτροπ-"]
    strip = lambda s: "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").lower()
    sizes = np.array([keys.count(f) for f in fam])
    fam_mean = np.array([(S[i].sum() - 1) / (len(fam) - 1) for i in range(len(fam))])
    gpca = PCA(2).fit(G_raw)  # as in the original Greek map: PCA on the raw centroids
    gk, gsil, glab = cluster(G)
    out["greek"] = {
        "n_verses": len(meta), "family_counts": {f: int(c) for f, c in zip(fam, sizes)},
        "centroid_pairs": int(len(iu[0])), "centroid_cos_min_mean_max": [float(S[iu].min()), float(S[iu].mean()), float(S[iu].max())],
        "polytrop_neighbours": neigh,
        "polytrop_verse_pair": float(T[pt[0], pt[1]]),
        "verse_pair_mean_all": float(T[vi].mean()), "verse_pair_mean_between_families": float(T[vi][between].mean()),
        "polytrop_pair_percentile": float((T[vi] < T[pt[0], pt[1]]).mean()),
        "polymetis_formula_count": sum("απαμειβομενος προσεφη πολυμητις" in strip(r["complete_source_verse"]) for r in meta if r["stem_key"] == "πολυμητ-"),
        "polytlas_formula_count": sum(all(w in strip(r["complete_source_verse"]) for w in ("πολυτλας", "διος", "οδυσσευς")) for r in meta if r["stem_key"] == "πολυτλα-"),
        "corr_family_mean_similarity_log_size": float(np.corrcoef(np.log(sizes), fam_mean)[0, 1]),
        "pca_variance": [float(v) for v in gpca.explained_variance_ratio_],
        "silhouette": gsil, "k": gk, "clusters": {f: int(l) for f, l in zip(fam, glab)},
    }
    def clean(o):
        if isinstance(o, dict): return {k: clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)): return round(float(o), 6)
        if isinstance(o, np.integer): return int(o)
        return o
    json.dump(clean(out), open(ANALYSIS / "reproduced_numbers.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("Wrote manuscript/analysis/reproduced_numbers.json and the figure-input CSVs")


if __name__ == "__main__":
    main()
