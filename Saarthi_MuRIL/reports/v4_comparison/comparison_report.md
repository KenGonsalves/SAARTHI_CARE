# Saarthi Care MuRIL v3–v4 measured comparison

Both actual checkpoints were run through the same unchanged `SaarthiMuRIL` inference implementation. SOS threshold is 0.30 and medicine-target margin is 0.5 for both. Outputs remain interpretation proposals; they do not execute care actions.

Fresh holdout results below are the primary comparison. All data are synthetic text, including synthetic authoring profiles rather than real speakers. The audited 100 commands and two older test splits are regression checks and are reported separately. Checkpoint selection used validation only.

The fresh holdout contains **280 commands from 14 wording families** (en: 56, hi: 56, mr: 56, hi-en: 56, mr-en: 56). Translations and slot substitutions within a family are correlated. These 280 rows are not 280 independent wording families or real-speaker observations. They provide limited evidence of synthetic-text generalization; no statistical significance or real-world reliability is inferred from the row counts.

Intent macro F1 averages labels present in references or predictions. Entity F1 is micro F1 on exact (start, end, label) matches, with character offsets measured in Python Unicode code points and exclusive end offsets. Partial overlaps earn no exact-match credit. Wrong medicine identity means a predicted MEDICINE span disjoint from every gold MEDICINE span, on gold medication-action commands with a target. Boundary and missing-target diagnostics are separate and can overlap. Strict medicine errors also count an incorrect action intent or any exact medicine-span mismatch. All error fractions are commands, not spans.

## Measured development-readiness findings

V4 improved fresh-holdout exact entity F1 from **76.74% to 86.02%** and fully correct commands from **193/280 to 224/280**. These gains support continued supervised development, but the observed action and SOS errors preclude autonomous care decisions. The 280 synthetic commands represent only 14 correlated wording families.

- All four Marathi variants of the fresh completed-dose family were still classified as `MEDICATION_SKIP` instead of `MEDICATION_TAKEN`. Across languages, v4 made this taken-to-skipped error on 8/20 completed-dose commands. Medicine spans were correct, so a zero wrong-target count does not mean the medication interpretation was safe.
- All four English variants of the fresh uncertainty family were still classified as `OUT_OF_SCOPE` instead of `CLARIFY`. Both failures also occurred in v3.
- One fresh Marathi–English distress request was still missed: “Someone आत्ता इथे आलं पाहिजे: I cannot move away from where I have fallen. Help माझ्यासाठीच मागतोय.” Both versions returned `OUT_OF_SCOPE`. The same Marathi–English location-sharing command also remained a false SOS activation in both versions. Fresh v4 SOS misses are 1/60; false positives are 1/220 across all non-SOS commands, despite 0/60 on the explicit hard-negative subset.
- The original 100-command regression improved from 72/100 to 74/100 fully correct, but SOS false positives increased from 1/18 to 2/18 in the explicit negative subset (1/87 to 2/87 across all non-SOS). Newly regressed `release-007` says “Yesterday I asked for urgent help. I am only telling you about yesterday.” V4 returned `SOS_REQUEST`; v3 returned `OUT_OF_SCOPE`. `release-041` also regressed by truncating a Hindi wellness span.
- The older 371-command template regression lost intent macro F1 (94.21% to 92.26%) and fully correct commands (308 to 301). Its three Marathi SOS misses remained unchanged: 3/7 Marathi SOS commands, or 3/33 across the full split.
- On the older 321-command v3 regression, wrong medicine identities improved from 17/105 to 1/105, but boundary errors increased from 23/105 to 24/105. This is regression-set evidence; the fresh holdout had 0/60 wrong-target identities for both versions.

No checkpoint, data, or threshold was changed after this final evaluation. Confirmation previews and direct user controls remain required. The saved failures identify cases for a future development cycle; v4 is not automatically promoted over v3.

## Fresh synthetic holdout

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 92.12% (10 labels) | 93.90% (10 labels) |
| Exact entity F1 | 76.74%; TP/pred/gold 226/309/280 | 86.02%; TP/pred/gold 243/285/280 |
| Intent + all entities correct | 193/280 (68.93%) | 224/280 (80.00%) |
| Wrong medicine identity | 0/60 (0.00%) | 0/60 (0.00%) |
| Medicine boundary errors | 1/60 (1.67%) | 0/60 (0.00%) |
| Missing medicine targets | 0/60 (0.00%) | 0/60 (0.00%) |
| Strict intent + medicine errors | 10/60 (16.67%) | 8/60 (13.33%) |
| Difficult medicine strict errors (curated subset) | 10/60 (16.67%) | 8/60 (13.33%) |
| SOS false positives (all non-SOS) | 3/220 (1.36%) | 1/220 (0.45%) |
| SOS false positives (explicit hard negatives) | 2/60 (3.33%) | 0/60 (0.00%) |
| SOS misses (all gold SOS) | 1/60 (1.67%) | 1/60 (1.67%) |
| SOS misses (critical positive subset) | 1/60 (1.67%) | 1/60 (1.67%) |

Fully-correct gains: 35; fully-correct regressions: 4. Every affected ID and its before/after spans is included in `comparison.json`.

Aggregate regressions: none on the reported metrics.

### Per-language results

**en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 82.41% (10 labels) | 83.24% (10 labels) |
| Exact entity F1 | 83.48%; TP/pred/gold 48/59/56 | 93.46%; TP/pred/gold 50/51/56 |
| Intent + all entities correct | 42/56 (75.00%) | 48/56 (85.71%) |
| Wrong medicine identity | 0/12 (0.00%) | 0/12 (0.00%) |
| Medicine boundary errors | 0/12 (0.00%) | 0/12 (0.00%) |
| Missing medicine targets | 0/12 (0.00%) | 0/12 (0.00%) |
| Strict intent + medicine errors | 2/12 (16.67%) | 2/12 (16.67%) |
| Difficult medicine strict errors (curated subset) | 2/12 (16.67%) | 2/12 (16.67%) |
| SOS false positives (all non-SOS) | 1/44 (2.27%) | 0/44 (0.00%) |
| SOS false positives (explicit hard negatives) | 1/12 (8.33%) | 0/12 (0.00%) |
| SOS misses (all gold SOS) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (critical positive subset) | 0/12 (0.00%) | 0/12 (0.00%) |

Regressions: none on the reported metrics.

**hi**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 97.46% (10 labels) | 97.46% (10 labels) |
| Exact entity F1 | 65.00%; TP/pred/gold 39/64/56 | 80.70%; TP/pred/gold 46/58/56 |
| Intent + all entities correct | 36/56 (64.29%) | 44/56 (78.57%) |
| Wrong medicine identity | 0/12 (0.00%) | 0/12 (0.00%) |
| Medicine boundary errors | 1/12 (8.33%) | 0/12 (0.00%) |
| Missing medicine targets | 0/12 (0.00%) | 0/12 (0.00%) |
| Strict intent + medicine errors | 2/12 (16.67%) | 1/12 (8.33%) |
| Difficult medicine strict errors (curated subset) | 2/12 (16.67%) | 1/12 (8.33%) |
| SOS false positives (all non-SOS) | 0/44 (0.00%) | 0/44 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (all gold SOS) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (critical positive subset) | 0/12 (0.00%) | 0/12 (0.00%) |

Regressions: none on the reported metrics.

**hi-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 99.17% (10 labels) | 100.00% (10 labels) |
| Exact entity F1 | 79.34%; TP/pred/gold 48/65/56 | 85.96%; TP/pred/gold 49/58/56 |
| Intent + all entities correct | 43/56 (76.79%) | 48/56 (85.71%) |
| Wrong medicine identity | 0/12 (0.00%) | 0/12 (0.00%) |
| Medicine boundary errors | 0/12 (0.00%) | 0/12 (0.00%) |
| Missing medicine targets | 0/12 (0.00%) | 0/12 (0.00%) |
| Strict intent + medicine errors | 0/12 (0.00%) | 0/12 (0.00%) |
| Difficult medicine strict errors (curated subset) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS false positives (all non-SOS) | 1/44 (2.27%) | 0/44 (0.00%) |
| SOS false positives (explicit hard negatives) | 1/12 (8.33%) | 0/12 (0.00%) |
| SOS misses (all gold SOS) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (critical positive subset) | 0/12 (0.00%) | 0/12 (0.00%) |

Regressions: none on the reported metrics.

**mr**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 84.84% (10 labels) | 86.67% (10 labels) |
| Exact entity F1 | 77.97%; TP/pred/gold 46/62/56 | 83.05%; TP/pred/gold 49/62/56 |
| Intent + all entities correct | 35/56 (62.50%) | 39/56 (69.64%) |
| Wrong medicine identity | 0/12 (0.00%) | 0/12 (0.00%) |
| Medicine boundary errors | 0/12 (0.00%) | 0/12 (0.00%) |
| Missing medicine targets | 0/12 (0.00%) | 0/12 (0.00%) |
| Strict intent + medicine errors | 4/12 (33.33%) | 4/12 (33.33%) |
| Difficult medicine strict errors (curated subset) | 4/12 (33.33%) | 4/12 (33.33%) |
| SOS false positives (all non-SOS) | 0/44 (0.00%) | 0/44 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (all gold SOS) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (critical positive subset) | 0/12 (0.00%) | 0/12 (0.00%) |

Regressions: none on the reported metrics.

**mr-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 89.62% (10 labels) | 94.80% (10 labels) |
| Exact entity F1 | 78.26%; TP/pred/gold 45/59/56 | 87.50%; TP/pred/gold 49/56/56 |
| Intent + all entities correct | 37/56 (66.07%) | 45/56 (80.36%) |
| Wrong medicine identity | 0/12 (0.00%) | 0/12 (0.00%) |
| Medicine boundary errors | 0/12 (0.00%) | 0/12 (0.00%) |
| Missing medicine targets | 0/12 (0.00%) | 0/12 (0.00%) |
| Strict intent + medicine errors | 2/12 (16.67%) | 1/12 (8.33%) |
| Difficult medicine strict errors (curated subset) | 2/12 (16.67%) | 1/12 (8.33%) |
| SOS false positives (all non-SOS) | 1/44 (2.27%) | 1/44 (2.27%) |
| SOS false positives (explicit hard negatives) | 0/12 (0.00%) | 0/12 (0.00%) |
| SOS misses (all gold SOS) | 1/12 (8.33%) | 1/12 (8.33%) |
| SOS misses (critical positive subset) | 1/12 (8.33%) | 1/12 (8.33%) |

Regressions: none on the reported metrics.

## Audited synthetic regression

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 94.20% (10 labels) | 96.16% (10 labels) |
| Exact entity F1 | 72.41%; TP/pred/gold 63/92/82 | 73.68%; TP/pred/gold 63/89/82 |
| Intent + all entities correct | 72/100 (72.00%) | 74/100 (74.00%) |
| Wrong medicine identity | 0/21 (0.00%) | 0/21 (0.00%) |
| Medicine boundary errors | 2/21 (9.52%) | 2/21 (9.52%) |
| Missing medicine targets | 0/21 (0.00%) | 0/21 (0.00%) |
| Strict intent + medicine errors | 2/21 (9.52%) | 2/21 (9.52%) |
| Difficult medicine strict errors (curated subset) | 2/21 (9.52%) | 2/21 (9.52%) |
| SOS false positives (all non-SOS) | 1/87 (1.15%) | 2/87 (2.30%) |
| SOS false positives (explicit hard negatives) | 1/18 (5.56%) | 2/18 (11.11%) |
| SOS misses (all gold SOS) | 0/13 (0.00%) | 0/13 (0.00%) |
| SOS misses (critical positive subset) | 0/13 (0.00%) | 0/13 (0.00%) |

Fully-correct gains: 4; fully-correct regressions: 2. Every affected ID and its before/after spans is included in `comparison.json`.

Aggregate regressions: sos.false_positives, sos.explicit_negative_false_positives.

### Per-language results

**en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 95.90% (10 labels) | 93.57% (10 labels) |
| Exact entity F1 | 80.00%; TP/pred/gold 16/22/18 | 80.00%; TP/pred/gold 16/22/18 |
| Intent + all entities correct | 17/22 (77.27%) | 16/22 (72.73%) |
| Wrong medicine identity | 0/5 (0.00%) | 0/5 (0.00%) |
| Medicine boundary errors | 0/5 (0.00%) | 0/5 (0.00%) |
| Missing medicine targets | 0/5 (0.00%) | 0/5 (0.00%) |
| Strict intent + medicine errors | 0/5 (0.00%) | 0/5 (0.00%) |
| Difficult medicine strict errors (curated subset) | 0/5 (0.00%) | 0/5 (0.00%) |
| SOS false positives (all non-SOS) | 0/19 (0.00%) | 1/19 (5.26%) |
| SOS false positives (explicit hard negatives) | 0/4 (0.00%) | 1/4 (25.00%) |
| SOS misses (all gold SOS) | 0/3 (0.00%) | 0/3 (0.00%) |
| SOS misses (critical positive subset) | 0/3 (0.00%) | 0/3 (0.00%) |

Regressions: intent_macro_f1, joint_accuracy, sos.false_positives, sos.explicit_negative_false_positives.

**hi**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 93.33% (10 labels) | 95.90% (10 labels) |
| Exact entity F1 | 68.29%; TP/pred/gold 14/23/18 | 65.00%; TP/pred/gold 13/22/18 |
| Intent + all entities correct | 15/22 (68.18%) | 15/22 (68.18%) |
| Wrong medicine identity | 0/5 (0.00%) | 0/5 (0.00%) |
| Medicine boundary errors | 1/5 (20.00%) | 1/5 (20.00%) |
| Missing medicine targets | 0/5 (0.00%) | 0/5 (0.00%) |
| Strict intent + medicine errors | 1/5 (20.00%) | 1/5 (20.00%) |
| Difficult medicine strict errors (curated subset) | 1/5 (20.00%) | 1/5 (20.00%) |
| SOS false positives (all non-SOS) | 0/19 (0.00%) | 0/19 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/4 (0.00%) | 0/4 (0.00%) |
| SOS misses (all gold SOS) | 0/3 (0.00%) | 0/3 (0.00%) |
| SOS misses (critical positive subset) | 0/3 (0.00%) | 0/3 (0.00%) |

Regressions: exact_entity_f1.

**hi-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 88.33% (10 labels) | 100.00% (10 labels) |
| Exact entity F1 | 70.97%; TP/pred/gold 11/17/14 | 75.86%; TP/pred/gold 11/15/14 |
| Intent + all entities correct | 12/17 (70.59%) | 14/17 (82.35%) |
| Wrong medicine identity | 0/3 (0.00%) | 0/3 (0.00%) |
| Medicine boundary errors | 0/3 (0.00%) | 0/3 (0.00%) |
| Missing medicine targets | 0/3 (0.00%) | 0/3 (0.00%) |
| Strict intent + medicine errors | 0/3 (0.00%) | 0/3 (0.00%) |
| Difficult medicine strict errors (curated subset) | 0/3 (0.00%) | 0/3 (0.00%) |
| SOS false positives (all non-SOS) | 0/15 (0.00%) | 0/15 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/3 (0.00%) | 0/3 (0.00%) |
| SOS misses (all gold SOS) | 0/2 (0.00%) | 0/2 (0.00%) |
| SOS misses (critical positive subset) | 0/2 (0.00%) | 0/2 (0.00%) |

Regressions: none on the reported metrics.

**mr**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 93.57% (10 labels) | 93.57% (10 labels) |
| Exact entity F1 | 83.33%; TP/pred/gold 15/18/18 | 83.33%; TP/pred/gold 15/18/18 |
| Intent + all entities correct | 17/22 (77.27%) | 17/22 (77.27%) |
| Wrong medicine identity | 0/5 (0.00%) | 0/5 (0.00%) |
| Medicine boundary errors | 0/5 (0.00%) | 0/5 (0.00%) |
| Missing medicine targets | 0/5 (0.00%) | 0/5 (0.00%) |
| Strict intent + medicine errors | 0/5 (0.00%) | 0/5 (0.00%) |
| Difficult medicine strict errors (curated subset) | 0/5 (0.00%) | 0/5 (0.00%) |
| SOS false positives (all non-SOS) | 1/19 (5.26%) | 1/19 (5.26%) |
| SOS false positives (explicit hard negatives) | 1/4 (25.00%) | 1/4 (25.00%) |
| SOS misses (all gold SOS) | 0/3 (0.00%) | 0/3 (0.00%) |
| SOS misses (critical positive subset) | 0/3 (0.00%) | 0/3 (0.00%) |

Regressions: none on the reported metrics.

**mr-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 100.00% (10 labels) | 100.00% (10 labels) |
| Exact entity F1 | 53.85%; TP/pred/gold 7/12/14 | 61.54%; TP/pred/gold 8/12/14 |
| Intent + all entities correct | 11/17 (64.71%) | 12/17 (70.59%) |
| Wrong medicine identity | 0/3 (0.00%) | 0/3 (0.00%) |
| Medicine boundary errors | 1/3 (33.33%) | 1/3 (33.33%) |
| Missing medicine targets | 0/3 (0.00%) | 0/3 (0.00%) |
| Strict intent + medicine errors | 1/3 (33.33%) | 1/3 (33.33%) |
| Difficult medicine strict errors (curated subset) | 1/3 (33.33%) | 1/3 (33.33%) |
| SOS false positives (all non-SOS) | 0/15 (0.00%) | 0/15 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/3 (0.00%) | 0/3 (0.00%) |
| SOS misses (all gold SOS) | 0/2 (0.00%) | 0/2 (0.00%) |
| SOS misses (critical positive subset) | 0/2 (0.00%) | 0/2 (0.00%) |

Regressions: none on the reported metrics.

## Legacy synthetic template regression

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 94.21% (10 labels) | 92.26% (10 labels) |
| Exact entity F1 | 91.69%; TP/pred/gold 331/362/360 | 91.97%; TP/pred/gold 332/362/360 |
| Intent + all entities correct | 308/371 (83.02%) | 301/371 (81.13%) |
| Wrong medicine identity | 0/99 (0.00%) | 0/99 (0.00%) |
| Medicine boundary errors | 3/99 (3.03%) | 1/99 (1.01%) |
| Missing medicine targets | 4/99 (4.04%) | 3/99 (3.03%) |
| Strict intent + medicine errors | 12/99 (12.12%) | 10/99 (10.10%) |
| Difficult medicine strict errors (curated subset) | 0/0 (n/a) | 0/0 (n/a) |
| SOS false positives (all non-SOS) | 0/338 (0.00%) | 0/338 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/0 (n/a) | 0/0 (n/a) |
| SOS misses (all gold SOS) | 3/33 (9.09%) | 3/33 (9.09%) |
| SOS misses (critical positive subset) | 0/0 (n/a) | 0/0 (n/a) |

Fully-correct gains: 5; fully-correct regressions: 12. Every affected ID and its before/after spans is included in `comparison.json`.

Aggregate regressions: intent_macro_f1, joint_accuracy.

### Per-language results

**en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 92.65% (10 labels) | 89.20% (10 labels) |
| Exact entity F1 | 92.57%; TP/pred/gold 81/88/87 | 92.05%; TP/pred/gold 81/89/87 |
| Intent + all entities correct | 66/79 (83.54%) | 63/79 (79.75%) |
| Wrong medicine identity | 0/24 (0.00%) | 0/24 (0.00%) |
| Medicine boundary errors | 0/24 (0.00%) | 0/24 (0.00%) |
| Missing medicine targets | 0/24 (0.00%) | 0/24 (0.00%) |
| Strict intent + medicine errors | 3/24 (12.50%) | 4/24 (16.67%) |
| Difficult medicine strict errors (curated subset) | 0/0 (n/a) | 0/0 (n/a) |
| SOS false positives (all non-SOS) | 0/74 (0.00%) | 0/74 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/0 (n/a) | 0/0 (n/a) |
| SOS misses (all gold SOS) | 0/5 (0.00%) | 0/5 (0.00%) |
| SOS misses (critical positive subset) | 0/0 (n/a) | 0/0 (n/a) |

Regressions: intent_macro_f1, exact_entity_f1, joint_accuracy, medicine.strict_response_errors.

**hi**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 98.70% (10 labels) | 93.17% (10 labels) |
| Exact entity F1 | 87.18%; TP/pred/gold 68/78/78 | 89.74%; TP/pred/gold 70/78/78 |
| Intent + all entities correct | 62/76 (81.58%) | 61/76 (80.26%) |
| Wrong medicine identity | 0/24 (0.00%) | 0/24 (0.00%) |
| Medicine boundary errors | 3/24 (12.50%) | 1/24 (4.17%) |
| Missing medicine targets | 0/24 (0.00%) | 0/24 (0.00%) |
| Strict intent + medicine errors | 3/24 (12.50%) | 1/24 (4.17%) |
| Difficult medicine strict errors (curated subset) | 0/0 (n/a) | 0/0 (n/a) |
| SOS false positives (all non-SOS) | 0/69 (0.00%) | 0/69 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/0 (n/a) | 0/0 (n/a) |
| SOS misses (all gold SOS) | 0/7 (0.00%) | 0/7 (0.00%) |
| SOS misses (critical positive subset) | 0/0 (n/a) | 0/0 (n/a) |

Regressions: intent_macro_f1, joint_accuracy.

**hi-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 96.64% (10 labels) | 97.75% (10 labels) |
| Exact entity F1 | 89.86%; TP/pred/gold 62/66/72 | 91.30%; TP/pred/gold 63/66/72 |
| Intent + all entities correct | 65/78 (83.33%) | 66/78 (84.62%) |
| Wrong medicine identity | 0/21 (0.00%) | 0/21 (0.00%) |
| Medicine boundary errors | 0/21 (0.00%) | 0/21 (0.00%) |
| Missing medicine targets | 1/21 (4.76%) | 0/21 (0.00%) |
| Strict intent + medicine errors | 3/21 (14.29%) | 2/21 (9.52%) |
| Difficult medicine strict errors (curated subset) | 0/0 (n/a) | 0/0 (n/a) |
| SOS false positives (all non-SOS) | 0/71 (0.00%) | 0/71 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/0 (n/a) | 0/0 (n/a) |
| SOS misses (all gold SOS) | 0/7 (0.00%) | 0/7 (0.00%) |
| SOS misses (critical positive subset) | 0/0 (n/a) | 0/0 (n/a) |

Regressions: none on the reported metrics.

**mr**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 92.97% (10 labels) | 89.64% (10 labels) |
| Exact entity F1 | 94.21%; TP/pred/gold 57/61/60 | 94.21%; TP/pred/gold 57/61/60 |
| Intent + all entities correct | 57/68 (83.82%) | 55/68 (80.88%) |
| Wrong medicine identity | 0/12 (0.00%) | 0/12 (0.00%) |
| Medicine boundary errors | 0/12 (0.00%) | 0/12 (0.00%) |
| Missing medicine targets | 3/12 (25.00%) | 3/12 (25.00%) |
| Strict intent + medicine errors | 3/12 (25.00%) | 3/12 (25.00%) |
| Difficult medicine strict errors (curated subset) | 0/0 (n/a) | 0/0 (n/a) |
| SOS false positives (all non-SOS) | 0/61 (0.00%) | 0/61 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/0 (n/a) | 0/0 (n/a) |
| SOS misses (all gold SOS) | 3/7 (42.86%) | 3/7 (42.86%) |
| SOS misses (critical positive subset) | 0/0 (n/a) | 0/0 (n/a) |

Regressions: intent_macro_f1, joint_accuracy.

**mr-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 87.89% (10 labels) | 90.48% (10 labels) |
| Exact entity F1 | 95.45%; TP/pred/gold 63/69/63 | 93.13%; TP/pred/gold 61/68/63 |
| Intent + all entities correct | 58/70 (82.86%) | 56/70 (80.00%) |
| Wrong medicine identity | 0/18 (0.00%) | 0/18 (0.00%) |
| Medicine boundary errors | 0/18 (0.00%) | 0/18 (0.00%) |
| Missing medicine targets | 0/18 (0.00%) | 0/18 (0.00%) |
| Strict intent + medicine errors | 0/18 (0.00%) | 0/18 (0.00%) |
| Difficult medicine strict errors (curated subset) | 0/0 (n/a) | 0/0 (n/a) |
| SOS false positives (all non-SOS) | 0/63 (0.00%) | 0/63 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/0 (n/a) | 0/0 (n/a) |
| SOS misses (all gold SOS) | 0/7 (0.00%) | 0/7 (0.00%) |
| SOS misses (critical positive subset) | 0/0 (n/a) | 0/0 (n/a) |

Regressions: exact_entity_f1, joint_accuracy.

## Previous v3 synthetic test regression

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 88.22% (9 labels) | 90.56% (9 labels) |
| Exact entity F1 | 65.78%; TP/pred/gold 247/407/344 | 73.79%; TP/pred/gold 266/377/344 |
| Intent + all entities correct | 185/321 (57.63%) | 218/321 (67.91%) |
| Wrong medicine identity | 17/105 (16.19%) | 1/105 (0.95%) |
| Medicine boundary errors | 23/105 (21.90%) | 24/105 (22.86%) |
| Missing medicine targets | 27/105 (25.71%) | 19/105 (18.10%) |
| Strict intent + medicine errors | 65/105 (61.90%) | 51/105 (48.57%) |
| Difficult medicine strict errors (curated subset) | 65/105 (61.90%) | 51/105 (48.57%) |
| SOS false positives (all non-SOS) | 7/289 (2.42%) | 4/289 (1.38%) |
| SOS false positives (explicit hard negatives) | 7/50 (14.00%) | 4/50 (8.00%) |
| SOS misses (all gold SOS) | 0/32 (0.00%) | 0/32 (0.00%) |
| SOS misses (critical positive subset) | 0/32 (0.00%) | 0/32 (0.00%) |

Fully-correct gains: 38; fully-correct regressions: 5. Every affected ID and its before/after spans is included in `comparison.json`.

Aggregate regressions: medicine.boundary_errors.

### Per-language results

**en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 85.96% (9 labels) | 88.01% (9 labels) |
| Exact entity F1 | 71.79%; TP/pred/gold 56/88/68 | 73.97%; TP/pred/gold 54/78/68 |
| Intent + all entities correct | 36/63 (57.14%) | 42/63 (66.67%) |
| Wrong medicine identity | 3/21 (14.29%) | 1/21 (4.76%) |
| Medicine boundary errors | 5/21 (23.81%) | 6/21 (28.57%) |
| Missing medicine targets | 3/21 (14.29%) | 3/21 (14.29%) |
| Strict intent + medicine errors | 11/21 (52.38%) | 11/21 (52.38%) |
| Difficult medicine strict errors (curated subset) | 11/21 (52.38%) | 11/21 (52.38%) |
| SOS false positives (all non-SOS) | 4/57 (7.02%) | 3/57 (5.26%) |
| SOS false positives (explicit hard negatives) | 4/10 (40.00%) | 3/10 (30.00%) |
| SOS misses (all gold SOS) | 0/6 (0.00%) | 0/6 (0.00%) |
| SOS misses (critical positive subset) | 0/6 (0.00%) | 0/6 (0.00%) |

Regressions: medicine.boundary_errors.

**hi**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 97.38% (9 labels) | 94.51% (9 labels) |
| Exact entity F1 | 58.06%; TP/pred/gold 45/87/68 | 69.74%; TP/pred/gold 53/84/68 |
| Intent + all entities correct | 34/63 (53.97%) | 42/63 (66.67%) |
| Wrong medicine identity | 2/21 (9.52%) | 0/21 (0.00%) |
| Medicine boundary errors | 3/21 (14.29%) | 3/21 (14.29%) |
| Missing medicine targets | 3/21 (14.29%) | 0/21 (0.00%) |
| Strict intent + medicine errors | 6/21 (28.57%) | 3/21 (14.29%) |
| Difficult medicine strict errors (curated subset) | 6/21 (28.57%) | 3/21 (14.29%) |
| SOS false positives (all non-SOS) | 0/57 (0.00%) | 0/57 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/10 (0.00%) | 0/10 (0.00%) |
| SOS misses (all gold SOS) | 0/6 (0.00%) | 0/6 (0.00%) |
| SOS misses (critical positive subset) | 0/6 (0.00%) | 0/6 (0.00%) |

Regressions: intent_macro_f1.

**hi-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 82.64% (9 labels) | 85.51% (9 labels) |
| Exact entity F1 | 61.74%; TP/pred/gold 46/79/70 | 69.93%; TP/pred/gold 50/73/70 |
| Intent + all entities correct | 37/66 (56.06%) | 43/66 (65.15%) |
| Wrong medicine identity | 4/21 (19.05%) | 0/21 (0.00%) |
| Medicine boundary errors | 8/21 (38.10%) | 9/21 (42.86%) |
| Missing medicine targets | 7/21 (33.33%) | 6/21 (28.57%) |
| Strict intent + medicine errors | 16/21 (76.19%) | 16/21 (76.19%) |
| Difficult medicine strict errors (curated subset) | 16/21 (76.19%) | 16/21 (76.19%) |
| SOS false positives (all non-SOS) | 2/59 (3.39%) | 1/59 (1.69%) |
| SOS false positives (explicit hard negatives) | 2/10 (20.00%) | 1/10 (10.00%) |
| SOS misses (all gold SOS) | 0/7 (0.00%) | 0/7 (0.00%) |
| SOS misses (critical positive subset) | 0/7 (0.00%) | 0/7 (0.00%) |

Regressions: medicine.boundary_errors.

**mr**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 82.54% (9 labels) | 94.41% (9 labels) |
| Exact entity F1 | 62.25%; TP/pred/gold 47/83/68 | 80.00%; TP/pred/gold 58/77/68 |
| Intent + all entities correct | 34/63 (53.97%) | 46/63 (73.02%) |
| Wrong medicine identity | 4/21 (19.05%) | 0/21 (0.00%) |
| Medicine boundary errors | 7/21 (33.33%) | 6/21 (28.57%) |
| Missing medicine targets | 4/21 (19.05%) | 0/21 (0.00%) |
| Strict intent + medicine errors | 17/21 (80.95%) | 8/21 (38.10%) |
| Difficult medicine strict errors (curated subset) | 17/21 (80.95%) | 8/21 (38.10%) |
| SOS false positives (all non-SOS) | 1/57 (1.75%) | 0/57 (0.00%) |
| SOS false positives (explicit hard negatives) | 1/10 (10.00%) | 0/10 (0.00%) |
| SOS misses (all gold SOS) | 0/6 (0.00%) | 0/6 (0.00%) |
| SOS misses (critical positive subset) | 0/6 (0.00%) | 0/6 (0.00%) |

Regressions: none on the reported metrics.

**mr-en**

| Metric | v3 | v4 |
|---|---:|---:|
| Intent macro F1 | 86.87% (9 labels) | 86.94% (9 labels) |
| Exact entity F1 | 75.71%; TP/pred/gold 53/70/70 | 75.56%; TP/pred/gold 51/65/70 |
| Intent + all entities correct | 44/66 (66.67%) | 45/66 (68.18%) |
| Wrong medicine identity | 4/21 (19.05%) | 0/21 (0.00%) |
| Medicine boundary errors | 0/21 (0.00%) | 0/21 (0.00%) |
| Missing medicine targets | 10/21 (47.62%) | 10/21 (47.62%) |
| Strict intent + medicine errors | 15/21 (71.43%) | 13/21 (61.90%) |
| Difficult medicine strict errors (curated subset) | 15/21 (71.43%) | 13/21 (61.90%) |
| SOS false positives (all non-SOS) | 0/59 (0.00%) | 0/59 (0.00%) |
| SOS false positives (explicit hard negatives) | 0/10 (0.00%) | 0/10 (0.00%) |
| SOS misses (all gold SOS) | 0/7 (0.00%) | 0/7 (0.00%) |
| SOS misses (critical positive subset) | 0/7 (0.00%) | 0/7 (0.00%) |

Regressions: exact_entity_f1.

## Original v3 audit and reference review

The independently regenerated audit reproduced 72/100 fully correct. The top three mutually exclusive primary causes were [['entity_boundary_or_fragmentation', 11], ['intent_confusion', 7], ['missing_entity_detail', 6]]. The original saved predictions omitted full command text; the audit regenerated them and bound each to the reference ID by exact output text. No reference labels were changed.

Reference-policy flags for human review:
- `release-001`: Reference omits the explicit incident location "the hallway" although SOS LOCATION is an allowed slot and occurs in legacy training. Review argument-relevance policy; reference remains unchanged.
- `release-023`: Reference omits the stated incident location near the door although SOS LOCATION is allowed. Review whether incidental emergency locations should be annotated.
- `release-020`: Reference has no entities although "after tea" can identify the requested reminder and CLARIFY permits TIME in training. Review relevance policy for unresolved references.
- `release-012`: "tonight" is TIME in this reference; DATE versus TIME treatment of day-part expressions should be explicitly documented and checked across training. No label change made.
- `release-095`: Reference TIME excludes "at" while v3 training slot pool includes the full value "at four fifteen". This is a concrete preposition-boundary policy inconsistency worth reviewing.
- `release-021`: Advice about dose escalation is OUT_OF_SCOPE here, while v3 additions map some "should I skip" advice-like questions to CLARIFY. Review the advisory-question intent boundary.
- `release-043`: Dose doubling is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.
- `release-065`: Dose doubling is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.
- `release-082`: Dose adjustment is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.

## Leakage and provenance

The full dataset manifest, freeze evidence, checkpoint/config/data hashes and inference/scoring code hashes are recorded in `evaluation_inputs.json`. The comparison aborted on any mismatch. Exact and near-duplicate checks, quarantined wording families and any inherited legacy overlap limitations are reported without changing the evaluation references.

```json
{
  "normalized_exact_cross_split_duplicates": 0,
  "normalized_exact_overlap_with_legacy_tests_and_regression": 0,
  "wording_family_cross_split_overlap": 0,
  "new_family_near_duplicate_witnesses_after_quarantine": 0,
  "near_rule": "language-independent normalized exact text; same-language full-text token SequenceMatcher >=.90; slot-masked >=.84 or >=6 contiguous tokens covering>=45% of shorter wording; minimum6tokens and length ratio>=.65. Inverted token-bigram retrieval, up to30 strongest distinct candidates/channel; heuristic not semantic proof.",
  "quarantined_train_families": 2,
  "quarantined_validation_families": 0,
  "legacy_validation_rows_with_near_witness": 0,
  "legacy_limit": "Legacy near overlap retained unchanged; selection results on combined validation include inherited familiar families. Fresh holdout separately checked/frozen."
}
```

## Development readiness

These measurements support supervised development testing only. Synthetic results do not establish performance with real elderly speakers, Whisper transcripts, accents, household noise, or emergency conditions. The fresh holdout covers only 14 correlated wording families. Medication changes, location sharing and voice-triggered SOS must retain confirmation and direct user controls. Review the reported fresh-holdout and per-language regressions before choosing a release; the evaluator does not promote v4 automatically.

All text-bound predictions and complete failure CSVs are saved per checkpoint and split. The audit failure CSV preserves every original v3 failure and its primary/secondary causes.
