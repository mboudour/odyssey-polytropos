#!/usr/bin/env python3
"""Embed the fifteen English spans (the twelve of the submission plus Murray,
Lawrence, Mandelbaum) with all-MiniLM-L6-v2, in three versions:
  A  spans in their submitted form (new spans as the head-noun phrase),
  B  without head noun or article,
  C  with each translator's own head noun throughout, articles and
     demonstratives as printed (Butler: "that ingenious hero").

Usage:  python3 embed_fifteen_spans.py
Needs no input files. Writes fifteen_span_embeddings.npz in the current folder.
"""
import platform
import numpy as np
import sentence_transformers
import torch
import transformers
from sentence_transformers import SentenceTransformer

NAMES = ["Butcher", "Butler", "Chapman", "Cowper", "Fagles", "Fitzgerald", "Lattimore",
         "Lombardo", "Pope", "Rieu", "Verity", "Wilson", "Murray", "Lawrence", "Mandelbaum"]

SPANS = {
    "A": ["so ready at need", "ingenious hero", "many a way / wound with his wisdom",
          "for shrewdness famed / genius versatile", "the man of twists and turns",
          "skilled in all ways of contending", "the man of many ways", "the cunning hero",
          "for wisdom's various arts renown'd", "that resourceful man", "the man of many turns",
          "a complicated man", "the man of many devices", "the various-minded man",
          "the man of many wiles"],
    "B": ["so ready at need", "ingenious", "many a way / wound with his wisdom",
          "for shrewdness famed / genius versatile", "of twists and turns",
          "skilled in all ways of contending", "of many ways", "cunning",
          "for wisdom's various arts renown'd", "resourceful", "of many turns",
          "complicated", "of many devices", "various-minded", "of many wiles"],
    "C": ["that man, so ready at need", "that ingenious hero",
          "the man that many a way / wound with his wisdom",
          "the man, for shrewdness famed / and genius versatile", "the man of twists and turns",
          "that man skilled in all ways of contending", "the man of many ways", "the cunning hero",
          "the man for wisdom's various arts renown'd", "that resourceful man",
          "the man of many turns", "a complicated man", "the man of many devices",
          "the various-minded man", "the man of many wiles"],
}


def main():
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    out = {"names": np.array(NAMES)}
    for version, spans in SPANS.items():
        emb = model.encode(spans, normalize_embeddings=True, convert_to_tensor=True)
        # .tolist() avoids the torch/NumPy version problem on this machine
        out[version] = np.array(emb.cpu().tolist(), dtype=np.float32)
        out[version + "_spans"] = np.array(spans)
    versions = (f"python {platform.python_version()}, numpy {np.__version__}, torch {torch.__version__}, "
                f"transformers {transformers.__version__}, sentence-transformers {sentence_transformers.__version__}")
    out["library_versions"] = np.array(versions)
    np.savez("fifteen_span_embeddings.npz", **out)
    print("Library versions:", versions)
    a = out["A"]
    print("Check: Wilson-Lattimore cosine =", round(float(a[11] @ a[6]), 4), "(submission: 0.4484)")
    print("Wrote fifteen_span_embeddings.npz")


if __name__ == "__main__":
    main()
