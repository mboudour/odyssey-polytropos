# Wilson-Centered Supplementary Comparison

This report reuses the validated 12 × 384 English embedding matrix. It does not re-embed text, assess translation correctness, or infer semantic equivalence.

## Anchor summary

| metric                                               |   value |   n_pairs | interpretation                                                                                                                               |
|:-----------------------------------------------------|--------:|----------:|:---------------------------------------------------------------------------------------------------------------------------------------------|
| Wilson mean cosine to explicit turn-phrase anchors   |  0.4132 |         3 | Descriptive mean similarity to Fagles, Lattimore, and Verity; the anchor choice follows literal English phrasing, not the provisional codes. |
| Wilson mean cosine to other non-anchor renderings    |  0.2456 |         8 | Descriptive mean similarity to the remaining eight non-anchor renderings.                                                                    |
| Wilson anchor-minus-non-anchor contrast              |  0.1676 |        11 | A within-set descriptive contrast only; it is not a population estimate or significance test.                                                |
| Internal mean cosine of explicit turn-phrase anchors |  0.6581 |         3 | The cohesion of Fagles, Lattimore, and Verity under the same encoder; it is not a semantic equivalence score.                                |

## Wilson’s nearest supplied spans

|   rank | comparison_translation   | comparison_span                         | is_explicit_turn_phrase_anchor   |   cosine_similarity |
|-------:|:-------------------------|:----------------------------------------|:---------------------------------|--------------------:|
|      1 | Lattimore                | the man of many ways                    | True                             |              0.4484 |
|      2 | Fagles                   | the man of twists and turns             | True                             |              0.4200 |
|      3 | Lombardo                 | the cunning hero                        | False                            |              0.3797 |
|      4 | Verity                   | the man of many turns                   | True                             |              0.3713 |
|      5 | Butler                   | ingenious hero                          | False                            |              0.3467 |
|      6 | Rieu                     | that resourceful man                    | False                            |              0.3452 |
|      7 | Chapman                  | many a way / wound with his wisdom      | False                            |              0.2844 |
|      8 | Fitzgerald               | skilled in all ways of contending       | False                            |              0.2642 |
|      9 | Cowper                   | for shrewdness famed / genius versatile | False                            |              0.2138 |
|     10 | Butcher                  | so ready at need                        | False                            |              0.0702 |
|     11 | Pope                     | for wisdom's various arts renown'd      | False                            |              0.0604 |

## Interpretation boundary

The anchor-minus-non-anchor contrast is a descriptive property of this one 12-item configuration under one sentence encoder. It neither proves that *πολύτροπος* means “complicated” nor establishes the correctness, intention, or historical reception of any translation.
