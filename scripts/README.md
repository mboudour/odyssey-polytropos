# Scripts

Run all scripts from the repository root.

## Reproducing the revised article

| Script | What it does | Command |
|---|---|---|
| `reproduce_results.py` | Recomputes every number reported in the text and tables from the stored embeddings (English versions A, B and C; the twelve spans of the first extraction; all Greek statistics). No model download needed. Writes `manuscript/analysis/reproduced_numbers.json`, the 105-pair table `english_pairwise_cosines_C.csv`, and the CSV inputs to Figures 1–3. | `python3 scripts/reproduce_results.py` |
| `plot_english_pca.py` | Figure 1: PCA map of the fifteen English spans (version C). | `python3 scripts/plot_english_pca.py data/english_rendering_pca_C.csv manuscript/figures/english_rendering_pca.png 17.3 12.6` |
| `plot_wilson_translationwide.py` | Figure 2: each span's mean cosine similarity to the other fourteen. | `python3 scripts/plot_wilson_translationwide.py` |
| `plot_wilson_many_turns.py` | Figure 3: Wilson-centered anchor comparison. | `python3 scripts/plot_wilson_many_turns.py` |
| `plot_greek_pca.py` | Figure 4: PCA map of the fourteen Greek family centroids. | `python3 scripts/plot_greek_pca.py embedding_exploration/greek_stem_centroid_map.csv manuscript/figures/greek_stem_centroid_pca.png 21.9 14.7` |

## Generating the embeddings (requires model download)

| Script | What it does | Command |
|---|---|---|
| `embed_fifteen_spans.py` | Embeds the fifteen English spans in versions A, B and C with all-MiniLM-L6-v2 (mean pooling, unit length). Its output was saved as `data/fifteen_span_embeddings_{A,B,C}.npy`. | `python3 scripts/embed_fifteen_spans.py` (writes `fifteen_span_embeddings.npz` in the current folder) |
| `embed_greek_verses.py` | Embeds the 217 Greek verses with Ancient-Greek-BERT (mean pooling over all attended tokens, max length 128) and forms the fourteen family centroids. Reproduces the stored `.npy` files exactly. | `python3 scripts/embed_greek_verses.py` |
| `headnoun_confound_check.py` | The head-noun control on the twelve spans of the first extraction. | `python3 scripts/headnoun_confound_check.py` (writes to the current folder; copies are in `manuscript/analysis/`) |
| `analyze_fifteen_spans.py` | Earlier version of the fifteen-span analysis, superseded by `reproduce_results.py`. | `python3 scripts/analyze_fifteen_spans.py fifteen_span_embeddings.npz` |

## Submission-era scripts (twelve spans; kept for the record)

`analyze_wilson_translationwide.py`, `validate_wilson_translationwide.py`, `analyze_wilson_many_turns.py`, `validate_embedding_outputs.py` and `redraw_greek_pca_collision_free.py` produced the results of the submitted version (twelve spans, as tagged `submission`). The last two need inputs from the original analysis layout that are not part of this repository.
