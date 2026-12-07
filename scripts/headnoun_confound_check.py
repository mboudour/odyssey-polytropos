#!/usr/bin/env python3
"""Head-noun and shared-vocabulary check for the twelve English spans.

Embeds three versions of the spans with all-MiniLM-L6-v2:
  A  as printed in the submission (spans as supplied),
  B  without any head noun ("man", "hero") or article,
  C  with each translator's own head noun included everywhere.
For each version it reports Wilson's cosine to every other span, the
anchor (Lattimore, Fagles, Verity) versus other-eight contrast, and, over
all 66 pairs, the correlation of cosine with word overlap (Jaccard) and
with the difference in span length.

Usage:  python3 headnoun_confound_check.py
Writes headnoun_pairwise.csv and headnoun_summary.csv in the current folder.
"""
import csv
import itertools
import re

import numpy as np
from sentence_transformers import SentenceTransformer

SPANS = {
    "A_as_submitted": {
        "Butcher": "so ready at need",
        "Butler": "ingenious hero",
        "Chapman": "many a way / wound with his wisdom",
        "Cowper": "for shrewdness famed / genius versatile",
        "Fagles": "the man of twists and turns",
        "Fitzgerald": "skilled in all ways of contending",
        "Lattimore": "the man of many ways",
        "Lombardo": "the cunning hero",
        "Pope": "for wisdom's various arts renown'd",
        "Rieu": "that resourceful man",
        "Verity": "the man of many turns",
        "Wilson": "a complicated man",
    },
    "B_no_head_noun": {
        "Butcher": "so ready at need",
        "Butler": "ingenious",
        "Chapman": "many a way / wound with his wisdom",
        "Cowper": "for shrewdness famed / genius versatile",
        "Fagles": "of twists and turns",
        "Fitzgerald": "skilled in all ways of contending",
        "Lattimore": "of many ways",
        "Lombardo": "cunning",
        "Pope": "for wisdom's various arts renown'd",
        "Rieu": "resourceful",
        "Verity": "of many turns",
        "Wilson": "complicated",
    },
    "C_head_noun_everywhere": {
        "Butcher": "that man, so ready at need",
        "Butler": "that ingenious hero",
        "Chapman": "the man that many a way / wound with his wisdom",
        "Cowper": "the man, for shrewdness famed / and genius versatile",
        "Fagles": "the man of twists and turns",
        "Fitzgerald": "that man skilled in all ways of contending",
        "Lattimore": "the man of many ways",
        "Lombardo": "the cunning hero",
        "Pope": "the man for wisdom's various arts renown'd",
        "Rieu": "that resourceful man",
        "Verity": "the man of many turns",
        "Wilson": "a complicated man",
    },
}
ANCHORS = {"Lattimore", "Fagles", "Verity"}


def words(text):
    return set(re.findall(r"[a-z']+", text.lower()))


def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    pair_rows, summary_rows = [], []
    for variant, spans in SPANS.items():
        names = list(spans)
        emb = model.encode([spans[n] for n in names], normalize_embeddings=True,
                           convert_to_tensor=True)
        # Go through plain lists so a torch/NumPy version mismatch does not matter.
        cos = np.array((emb @ emb.T).cpu().tolist())
        idx = {n: i for i, n in enumerate(names)}
        sims, jac, dlen = [], [], []
        for a, b in itertools.combinations(names, 2):
            wa, wb = words(spans[a]), words(spans[b])
            j = len(wa & wb) / len(wa | wb)
            d = abs(len(spans[a].split()) - len(spans[b].split()))
            c = float(cos[idx[a], idx[b]])
            sims.append(c); jac.append(j); dlen.append(d)
            pair_rows.append([variant, a, b, round(c, 4), round(j, 4), d])
        w = {n: float(cos[idx["Wilson"], idx[n]]) for n in names if n != "Wilson"}
        anchor = np.mean([w[n] for n in ANCHORS])
        other = np.mean([v for n, v in w.items() if n not in ANCHORS])
        nearest = max(w, key=w.get)
        summary_rows.append([
            variant,
            nearest, round(w[nearest], 4),
            round(w["Lattimore"], 4),
            round(anchor, 4), round(other, 4), round(anchor - other, 4),
            round(float(np.corrcoef(sims, jac)[0, 1]), 4),
            round(float(np.corrcoef(sims, dlen)[0, 1]), 4),
        ])
    with open("headnoun_pairwise.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["variant", "span_a", "span_b", "cosine", "word_jaccard", "length_difference"])
        wr.writerows(pair_rows)
    with open("headnoun_summary.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["variant", "wilson_nearest", "wilson_nearest_cosine", "wilson_lattimore_cosine",
                     "wilson_mean_to_anchors", "wilson_mean_to_other8", "anchor_minus_other",
                     "corr_cosine_jaccard", "corr_cosine_length_difference"])
        wr.writerows(summary_rows)
    print("Wrote headnoun_pairwise.csv and headnoun_summary.csv")


if __name__ == "__main__":
    main()
