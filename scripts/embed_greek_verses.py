#!/usr/bin/env python3
"""Generate the Greek verse embeddings and family centroids.

Each of the 217 verses in embedding_exploration/greek_candidate_embedding_metadata.csv
is encoded with pranaydeeps/Ancient-Greek-BERT (fixed commit); the verse vector is
the mean of the final-layer token vectors over the attended tokens (maximum length
128). Each family centroid is the plain mean of its verse vectors.

Re-running this script reproduces embedding_exploration/greek_candidate_embeddings.npy
and greek_stem_centroid_embeddings.npy exactly (checked against the stored files).

Usage (from the repository root):  python3 scripts/embed_greek_verses.py
Writes greek_candidate_embeddings_rerun.npy and greek_stem_centroid_embeddings_rerun.npy
to embedding_exploration/.
"""
import csv
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = "pranaydeeps/Ancient-Greek-BERT"
REVISION = "5e3e29ece1d63029baa226f11105b1e8277c4f07"
FOLDER = Path(__file__).resolve().parents[1] / "embedding_exploration"


def main():
    with open(FOLDER / "greek_candidate_embedding_metadata.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with open(FOLDER / "greek_stem_centroid_map.csv", encoding="utf-8") as f:
        families = [r["stem_key"] for r in csv.DictReader(f)]

    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModel.from_pretrained(MODEL, revision=REVISION)
    model.eval()

    vectors = []
    with torch.no_grad():
        for row in rows:
            enc = tokenizer(row["complete_source_verse"], return_tensors="pt",
                            truncation=True, max_length=128)
            hidden = model(**enc).last_hidden_state[0]
            mask = enc["attention_mask"][0].unsqueeze(-1).float()
            # .tolist() avoids a torch/NumPy version dependency
            vectors.append(((hidden * mask).sum(0) / mask.sum()).tolist())
    verses = np.array(vectors, dtype=np.float32)

    keys = [r["stem_key"] for r in rows]
    centroids = np.array([verses[[i for i, k in enumerate(keys) if k == fam]].mean(0)
                          for fam in families], dtype=np.float32)

    np.save(FOLDER / "greek_candidate_embeddings_rerun.npy", verses)
    np.save(FOLDER / "greek_stem_centroid_embeddings_rerun.npy", centroids)
    print("Wrote greek_candidate_embeddings_rerun.npy and greek_stem_centroid_embeddings_rerun.npy")


if __name__ == "__main__":
    main()
