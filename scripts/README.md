# Scripts

This folder separates executable and reproducibility-oriented files from the manuscript, figures, fonts, bibliography, and bundled analysis data. The manuscript itself does not execute the Python scripts; only the build script is required to compile the paper.

| File | Purpose | Use in this project |
|---|---|---|
| `build_xelatex.sh` | Builds the manuscript with XeLaTeX and BibTeX. | Run from the project root with `bash scripts/build_xelatex.sh`. It compiles the self-contained manuscript using bundled figures and fonts. |
| `analyze_wilson_many_turns.py` | Reproduces the Wilson-centered descriptive comparison from the supplied 12-item English embedding matrix and metadata. | Run from the project root with `python3 scripts/analyze_wilson_many_turns.py`. It writes numeric outputs to `manuscript/analysis/`. It does not call a model service or create inferential tests. |
| `plot_wilson_many_turns.py` | Recreates the supplementary Wilson–many-turns figure from the output of the preceding analysis and the supplied English PCA map. | Run after the analysis script with `python3 scripts/plot_wilson_many_turns.py`. It writes `manuscript/figures/wilson_many_turns_comparison.png`. |
| `redraw_greek_pca_collision_free.py` | Produces the collision-free Greek PCA annotation layout. | Retained for methodological transparency. Re-running it requires the original Greek analysis inputs; the validated PNG is already in `manuscript/figures/`. |
| `validate_embedding_outputs.py` | Runs deterministic integrity checks on the original embedding outputs. | Retained for methodological transparency. Re-running it requires the original analysis-output layout; the final manuscript does not require it. |

The project’s current supplementary data live in `data/`, and the generated report, ranked comparison table, and validation notes live in `manuscript/analysis/`. The English comparison is intentionally descriptive: it uses a fixed, curated 12-rendering set and does not establish a general population result, translation quality judgment, or lexical definition.
