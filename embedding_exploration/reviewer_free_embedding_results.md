# Reviewer-Free Exploratory Embedding Analysis of Candidate Odysseus Descriptor Families

## Status and scope

This report documents a **reviewer-free computational exploration**, not a validated inventory of Odysseus’ epithets, attributes, stances, lemmata, or translations. The Greek input consists of literal source rows inherited from the stemmed candidate table. Every published row retains its exact source verse and a canonical book-and-line locator, but **no morphological analysis, referent resolution, or literary classification was performed in this run**.

The exercise is useful only for two limited purposes: first, to identify contextual-vector proximity among *pre-existing candidate stem families*; and second, to map proximity among twelve pre-extracted English renderings of `πολυτροπ-`. It must not be used to conclude that a candidate is an Odyssean descriptor, that two candidates are semantically equivalent, or that the candidate set is exhaustive.

## Inputs and evidence integrity

| Input | Quantity | Evidence status |
|---|---:|---|
| Perseus Ancient Greek *Odyssey* source lines | 12,107 | UTF-8 source text; SHA-256 `dd6b8fa403f766716707a3cf6c90fe03c86b1491f77522c0f9744f1e50a6e91a` |
| Literal Greek candidate occurrences | 217 | Derived from the prior stemmed candidate table; **referent and role unassessed** |
| Candidate stem families | 14 | Orthographic source families, not asserted dictionary lemmata |
| Pre-extracted English spans for `πολυτροπ-` | 12 | Inherited provisional spans; not revalidated here |

During validation, a locator-display problem was identified: a numeric CSV interpretation had rendered locators such as `10.330` as `10.33`. The repair process re-resolved every row against the literal source verse. The final integrity validator reports **217/217 exact canonical source resolutions**, **0** locus mismatches, **0** verse mismatches, and **0** source-form mismatches. The full row-level audit is available in `canonical_locus_restoration_audit.csv`.

> The integrity pass validates only that a recorded source form occurs in the recorded verse at the recorded canonical locus. It does not validate stem, lemma, accentuation, referent, grammatical role, or interpretation.

## Computational method

The Greek component mean-pooled the token representations of each complete, literal source verse using the public `pranaydeeps/Ancient-Greek-BERT` encoder at revision `5e3e29ece1d63029baa226f11105b1e8277c4f07`. The model was run on CPU with a maximum length of 128 tokens. No Greek verse was truncated; the recorded unknown-token rate was 4.27%. Ancient-Greek-BERT is an appropriate *contextual representation* to test in this setting, but it is not a lexical authority [1] [2].

For Greek families, the analysis averaged the embeddings of their inherited candidate verses into a family centroid. It then computed cosine similarity, an exploratory agglomerative clustering display, and a two-dimensional PCA projection. For English, the analysis embedded only the twelve pre-extracted renderings using `sentence-transformers/all-MiniLM-L6-v2`, then applied the same similarity and display steps. The English model is used only to compare English phrases, not to resolve Greek meanings.

The approach follows the limited use of vector-space and sentence embeddings as aids to contextual comparison rather than substitutes for philological judgement [3] [4]. No MLP was trained because the reviewer-free dataset contains no validated gold labels.

## Computational results

### English rendering proximity

The 12 English rendering vectors produced an exploratory two-cluster display. Its selected two-cluster cosine silhouette was **0.2300**; this is a display statistic, not a claim of two translation types. The strongest directly computed pairwise proximities were as follows.

| Rank | Translation pair | Pre-extracted spans | Cosine similarity |
|---:|---|---|---:|
| 1 | Lattimore – Verity | `the man of many ways` – `the man of many turns` | 0.7725 |
| 2 | Fagles – Verity | `the man of twists and turns` – `the man of many turns` | 0.7000 |
| 3 | Butler – Lombardo | `ingenious hero` – `the cunning hero` | 0.5941 |
| 4 | Chapman – Lattimore | `many a way / wound with his wisdom` – `the man of many ways` | 0.5390 |
| 5 | Cowper – Lombardo | `for shrewdness famed / genius versatile` – `the cunning hero` | 0.5357 |

These quantities report **vector proximity of the supplied English spans**. They do not establish translation equivalence, source adequacy, semantic classification, or a fact about a translator’s intention.

![PCA display of the twelve English rendering embeddings](english_rendering_pca.png)

### Greek contextual candidate-family proximity

The Greek component represents **217 entire candidate verses** and then averages them by the 14 inherited source families. The selected two-cluster display had a cosine silhouette of **0.3920**. This is not a semantic taxonomy, because a centroid of whole verses can reflect formulaic context, narrative setting, speaker, metrical phraseology, or other source-text regularities.

For the source family `πολυτροπ-`, the nearest family centroids under this particular representation were:

| Rank | Neighbor family | Cosine similarity | Supporting source-locus examples |
|---:|---|---:|---|
| 1 | `πολυφρον-` | 0.8118 | `πολυτροπ-`: 1.1, 10.330; `πολυφρον-`: 1.83, 8.297, 8.327, 14.424, 14.464 |
| 2 | `ποικιλομητ-` | 0.7852 | `πολυτροπ-`: 1.1, 10.330; `ποικιλομητ-`: 3.163, 7.168, 13.293, 22.115, 22.202 |
| 3 | `δαιφρον-` | 0.7798 | `πολυτροπ-`: 1.1, 10.330; `δαιφρον-`: 1.48, 1.180, 1.418, 3.163, 4.687 |
| 4 | `μεγαλητορ-` | 0.7791 | `πολυτροπ-`: 1.1, 10.330; `μεγαλητορ-`: 3.432, 4.143, 4.797, 5.81, 5.149 |
| 5 | `πτολιπορθ-` | 0.7750 | `πολυτροπ-`: 1.1, 10.330; `πτολιπορθ-`: 8.3, 9.504, 9.530, 14.447, 16.442 |

The table is useful as a **review queue**: it identifies which literal contexts are worth comparing first. It is not evidence that `πολυτροπ-` has the same meaning as any listed family, or that all listed occurrences refer to Odysseus.

![PCA display of Greek candidate-family verse centroids](greek_stem_centroid_pca.png)

## What the reviewer-free result supports

The computation supports a reproducible way to prioritize verses and English renderings for later inspection. It also shows that the pre-extracted English phrases form local proximity pairs under a fixed English embedding model, and that the inherited Greek candidate windows form local proximity pairs under a fixed Ancient Greek contextual encoder.

The computation does **not** support a list of “all epithets,” a reliable attribution of every candidate to Odysseus, a dictionary-level analysis of any stem family, an automatic translation study, an MLP classifier, or statistical generalisation beyond these fixed inputs. Any future supervised MLP requires an independently reviewed annotation set and book-/formula-family-held-out evaluation.

## Reproduction and deliverables

Run the following from the corpus root after installing the dependencies recorded in the scripts:

```bash
python3 run_reviewer_free_embedding_analysis.py
python3 repair_embedding_loci.py
python3 validate_embedding_outputs.py
```

The first program recreates the exploratory embeddings and displays. The second restores canonical source locators from literal source-verse evidence if CSV numeric coercion occurs. The third verifies row counts, embedding dimensions, source-locus agreement, source-verse agreement, and surface-form containment.

| File | Purpose |
|---|---|
| `run_reviewer_free_embedding_analysis.py` | Reproducible reviewer-free embedding run |
| `repair_embedding_loci.py` | Canonical-locus repair with an evidence audit |
| `validate_embedding_outputs.py` | Deterministic integrity checks |
| `run_manifest.json` | Model versions, source hashes, inputs, and run limitations |
| `canonical_locus_restoration_audit.csv` | Row-level locator repair evidence |
| `embedding_output_integrity_report.json` | Machine-readable validation result |
| `english_rendering_nearest_neighbors.csv` | English vector-proximity output |
| `greek_stem_nearest_neighbors.csv` | Greek contextual vector-proximity output |

## References

[1]: https://aclanthology.org/2021.latechclfl-1.15/ "Singh et al. (2021), A Pilot Study for BERT Language Modelling and Morphological Analysis for Ancient and Medieval Greek"

[2]: https://huggingface.co/pranaydeeps/Ancient-Greek-BERT "Ancient-Greek-BERT model card"

[3]: https://aclanthology.org/2023.alp-1.2/ "Krahn et al. (2023), Sentence Embedding Models for Ancient Greek Using Multilingual Knowledge Distillation"

[4]: https://aclanthology.org/2019.tal-3.4.pdf "Rodda, Probert, and McGillivray (2019), Vector Space Models of Ancient Greek Word Meaning, and a Case Study on Homer"
