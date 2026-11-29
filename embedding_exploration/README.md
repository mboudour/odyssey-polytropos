# Reviewer-Free Exploratory Embedding Run

## Scope

This run embeds **literal candidate Greek verse occurrences** already present in the stemmed source-form table and the twelve pre-extracted English renderings of `πολυτροπ-`. It does not validate referents, lemmata, stems, translation spans, or semantic classes.

| Quantity | Value |
|---|---:|
| Literal Greek candidate occurrences | 217 |
| Candidate stem families | 14 |
| English renderings of `πολυτροπ-` | 12 |
| Greek embedding model | `pranaydeeps/Ancient-Greek-BERT` |
| English embedding model | `sentence-transformers/all-MiniLM-L6-v2` |

## Outputs

The Greek output maps mean embeddings of literal candidate-verse occurrences by existing stem key. The English output maps embeddings of the existing English rendering spans. `nearest_neighbors` files make all similarity claims inspectable as source IDs and texts; `.npy` files contain the vectors; the manifest records model versions, input checksums, and tokenizer diagnostics.

> **Interpretation boundary:** a close vector neighbour is an exploratory similarity signal only. It is not evidence that two spans have the same lemma, referent, formulaic status, or translation meaning.
