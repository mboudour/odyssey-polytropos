# odyssey-polytropos

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24902862.svg)](https://doi.org/10.5281/zenodo.24902862)

Data and code for the article *Odysseus πολύτροπος or complicated? An Exploratory Study of Homeric Greek Descriptor Families and Fifteen English Translations of the Odyssey* (Moses Boudourides, *AI & Antiquity*, forthcoming).

## Contents

| Folder | Contents |
|---|---|
| `data/` | The fifteen English spans aligned to *Od.* 1.1 in three versions (`fifteen_spans.csv`; version C, with each translator's head noun, is the main analysis), their 384-dimensional embeddings (`fifteen_span_embeddings_{A,B,C}.npy`) and the PCA coordinates of Figure 1 (`english_rendering_pca_C.csv`). The files for the twelve spans as first submitted are kept alongside. |
| `embedding_exploration/` | The Greek inventory of 217 verse occurrences across fourteen stem families (`greek_candidate_embedding_metadata.csv`), the verse and family-centroid embeddings, the centroid PCA map, nearest neighbours, silhouette diagnostics and the run manifest (`run_manifest.json`) with model identifiers, commit hash, random seed and input checksums. |
| `manuscript/analysis/` | Results for the fifteen spans (`fifteen_span_results.json`, `*_C.csv`), the head-noun control, and the analysis outputs of the submission. |
| `manuscript/figures/` | The figures of the article. |
| `scripts/` | Analysis and plotting scripts; `scripts/reproduce_results.py` recomputes every reported number from the stored embeddings (see `scripts/README.md`). |

## Models

- English: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Greek: `pranaydeeps/Ancient-Greek-BERT` (768 dimensions), commit `5e3e29ece1d63029baa226f11105b1e8277c4f07`, maximum length 128.

## Texts

Only the short English spans (a few words each) are included. The full translations are not distributed, since most are under copyright. The Greek verses are quoted from the Perseus Digital Library text of the *Odyssey* (A. T. Murray, 1919).

## Versions

The tag `submission` marks the materials as submitted; later commits contain the revision.

## Licence

Code under the MIT License; data and derived tables under CC BY 4.0 (see `LICENSE`).

## How to cite

Boudourides, M. (2026). *Data and code for "Odysseus πολύτροπος or complicated?"* Zenodo. https://doi.org/10.5281/zenodo.24902862
