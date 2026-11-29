# Translation-wide descriptive profile of Wilson’s `complicated`

## Scope and warning

Descriptive comparison of fixed sentence-embedding vectors for twelve pre-extracted English spans at Odyssey 1.1. No result here establishes translational adequacy, Homeric lexical meaning, authorial intention, or reader response.

## Reproducible results

Across the 12 supplied spans, Wilson’s `a complicated man` has mean cosine similarity 0.2913 to the other eleven. It ranks 5 of 12 when rankings run from lowest to highest mean proximity. Its cosine similarity to the normalized leave-one-out centroid is 0.4778, ranking 5 of 12 from lowest to highest. Its nearest individual neighbor is Lattimore (0.4484).

The exact token `complicated` occurs in Wilson alone among the twelve supplied spans. This lexical fact should not be inflated into an assertion that Wilson alone captures or misses Homeric meaning.

## Label-stratified comparison

Using only the pre-existing, provisional annotation labels, Wilson’s mean proximity to the seven spans carrying `MULT` is 0.2947; its mean proximity to the four other non-`MULT` comparison spans is 0.2855. The difference (`MULT` minus non-`MULT`) is 0.0092. Because the labels and span boundaries are provisional, this is an audit-friendly descriptive contrast rather than a test of translation semantics.

## Files

`wilson_translationwide_outlier_metrics.csv` contains one row per translation; `wilson_translationwide_pairwise_cosines.csv` contains all 66 unordered pairwise comparisons; and `wilson_translationwide_summary.json` stores the reported values.
