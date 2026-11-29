# odyssey-polytropos

Data and code for the article *Odysseus πολύτροπος or complicated? An Exploratory Study of Homeric Greek Descriptor Families and Twelve English Translations of the Odyssey* (Moses Boudourides, *AI & Antiquity*, forthcoming).

## Contents

| Folder | Contents |
|---|---|
| `data/` | The twelve English spans aligned to *Od.* 1.1 (`polytropon_seed_annotations.csv`), their 384-dimensional embeddings (`english_rendering_embeddings.npy`), PCA coordinates and nearest neighbours. |
| `embedding_exploration/` | The Greek inventory of 217 verse occurrences across fourteen stem families (`greek_candidate_embedding_metadata.csv`), the verse and family-centroid embeddings, the centroid PCA map, nearest neighbours, silhouette diagnostics and the run manifest (`run_manifest.json`) with model identifiers, commit hash, random seed and input checksums. |
| `manuscript/analysis/` | Pairwise cosine tables, Wilson-centred metrics and the anchor comparison. |
| `manuscript/figures/` | The figures of the article. |
| `scripts/` | Analysis, validation and plotting scripts (see `scripts/README.md`). |

## Models

- English: `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions).
- Greek: `pranaydeeps/Ancient-Greek-BERT` (768 dimensions), commit `5e3e29ece1d63029baa226f11105b1e8277c4f07`, maximum length 128.

## Texts

Only the short English spans (a few words each) are included. The full translations are not distributed, since most are under copyright. The Greek verses are quoted from the Perseus Digital Library text of the *Odyssey* (A. T. Murray, 1919).

## Versions

The tag `submission` marks the materials as submitted; later commits contain the revision.
