# Scripts

Analysis, validation and plotting scripts. Run them from the repository root.

| File | Purpose | Use in this project |
|---|---|---|
| `analyze_wilson_translationwide.py` | Computes Wilson's position within the full twelve-item English matrix (pairwise cosines, mean proximity, leave-one-out centroid proximity). | `python3 scripts/analyze_wilson_translationwide.py`; writes to `manuscript/analysis/`. |
| `validate_wilson_translationwide.py` | Checks the outputs of the preceding script against the embedding matrix. | `python3 scripts/validate_wilson_translationwide.py`. |
| `plot_wilson_translationwide.py` | Figure 2: each span's mean cosine similarity to the other eleven. | `python3 scripts/plot_wilson_translationwide.py`. |
| `plot_english_pca.py` | Figure 1: PCA map of the twelve English span embeddings. | `python3 scripts/plot_english_pca.py data/english_rendering_embedding_map.csv manuscript/figures/english_rendering_pca.png`. |
| `headnoun_confound_check.py` | Re-embeds the twelve spans as submitted, without head nouns, and with head nouns throughout; reports Wilson's anchor contrast and the correlation of cosine with word overlap and length difference. | `python3 scripts/headnoun_confound_check.py`; writes `headnoun_summary.csv` and `headnoun_pairwise.csv` (copies in `manuscript/analysis/`). Requires `sentence-transformers`. |
| `embed_greek_verses.py` | Generates the 217 Greek verse embeddings (Ancient-Greek-BERT, mean pooling over attended tokens, max length 128) and the fourteen family centroids (plain means). Reproduces the stored `.npy` files exactly. | `python3 scripts/embed_greek_verses.py`; writes `*_rerun.npy` files to `embedding_exploration/`. Requires `transformers` and `torch`. |
| `analyze_wilson_many_turns.py` | Reproduces the Wilson-centered descriptive comparison from the supplied 12-item English embedding matrix and metadata. | Run from the project root with `python3 scripts/analyze_wilson_many_turns.py`. It writes numeric outputs to `manuscript/analysis/`. It does not call a model service or create inferential tests. |
| `plot_wilson_many_turns.py` | Recreates the supplementary Wilson–many-turns figure from the output of the preceding analysis and the supplied English PCA map. | Run after the analysis script with `python3 scripts/plot_wilson_many_turns.py`. It writes `manuscript/figures/wilson_many_turns_comparison.png`. |
| `redraw_greek_pca_collision_free.py` | Produces the collision-free Greek PCA annotation layout. | Retained for methodological transparency. Re-running it requires the original Greek analysis inputs; the validated PNG is already in `manuscript/figures/`. |
| `validate_embedding_outputs.py` | Runs deterministic integrity checks on the original embedding outputs. | Retained for methodological transparency. Re-running it requires the original analysis-output layout; the final manuscript does not require it. |

The project’s current supplementary data live in `data/`, and the generated report, ranked comparison table, and validation notes live in `manuscript/analysis/`. The English comparison is intentionally descriptive: it uses a fixed, curated 12-rendering set and does not establish a general population result, translation quality judgment, or lexical definition.
