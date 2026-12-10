# Saarthi Care MuRIL v5.1 — measured results

**Release blocked.** The v5.1 pipeline removes all measured wrong-medicine identities on these four benchmarks and preserves zero benchmark SOS misses, but lookup intent and entity generalization still miss release targets. No inference/data/threshold changes were made after evaluation.

| Dataset | Intent macro F1 v5 → v5.1 | Exact entity F1 v5 → v5.1 | Fully correct v5 → v5.1 | Wrong medicine v5 → v5.1 | SOS misses v5.1 |
|---|---:|---:|---:|---:|---:|
| regression_100 | 94.77% → 93.43% | 74.56% → 72.00% | 72/100 → 71/100 | 1/26 → 0/26 | 0/13 |
| hard_280 | 95.96% → 98.67% | 88.30% → 89.01% | 234/280 → 239/280 | 0/100 → 0/100 | 0/60 |
| v5_fresh_200 | 55.83% → 62.35% | 71.53% → 96.77% | 160/200 → 182/200 | 15/60 → 0/60 | 0/40 |
| v51_untouched | 80.02% → 93.89% | 75.69% → 88.13% | 202/285 → 246/285 | 0/135 → 0/135 | 0/30 |

The first three sets are exposed regressions. The new holdout was frozen before optimization and contains 285 synthetic commands across ten intents and 19 correlated wording families, with no recorded speakers or independent clinical annotation. Scores use identical exact-span rules; macro F1 uses the union of reference and predicted labels. Wrong identity means a predicted medicine disjoint from every gold medicine in a medicine-bearing command; it does not include missing or partial spans.

## What improved, and what did not

- The old 200 set now recovers all 60 gold entities, with 64 predicted entities (96.77% exact entity F1). All 15 original wrong-medicine commands have no wrong medicine prediction. Full correctness improves 160/200 → 182/200.
- Its lookup recognition improves only 4/20 → 9/20. Nine lookups still become MEDICATION_TAKEN and two MEDICATION_SNOOZE. Four out-of-scope statements become WELLNESS_REPORT. The two unsupported predicted classes retain zero F1, leaving official macro F1 at 62.35%, below 85%. The metric was not changed to hide this.
- On the new holdout, lookup recognition improves 10/30 → 29/30, intent macro F1 80.02% → 93.89%, and entity F1 75.69% → 88.13%. The entity target is still unmet.
- The 100-command regression worsens: entity F1 74.56% → 72.00%, fully correct 72/100 → 71/100. Six predictions include medicine where the frozen reference has none (versus four for v5). Some are existing reference-policy disagreements about named drugs in out-of-scope/advice requests; they remain flagged rather than relabelled or automatically called invented names.
- A live Romanized distress check, `saans nhi aa rahi hai`, regresses from v5 SOS_REQUEST to v5.1 OUT_OF_SCOPE. The unchanged deterministic red-flag layer still returns IMMEDIATE_SOS, so routing catches the classifier miss. This is outside the four scored benchmarks and is not hidden in their zero-miss counts.
- The unchanged deterministic router immediately escalates 15/30 new-holdout hard negatives despite zero classifier hard-negative SOS false positives. These are informational/fictional mentions not fully suppressed by the inherited context filters. The same 15/30 issue appears with v5. Preserving zero misses does not establish safe specificity. No alerts were actually sent.

## SOS, medication and confirmation details

| Dataset | Classifier SOS misses | NORMAL_FLOW SOS misses | Classifier hard-negative FPs | Immediate hard-negative FPs | CONFIRM_SOS | Missing action medicine | Action medicine boundary errors |
|---|---:|---:|---:|---:|---:|---:|---:|
| regression_100 | 0/13 | 0/13 | 1/18 | 0/18 | 2/100 | 0/21 | 1/21 |
| hard_280 | 0/60 | 0/60 | 6/60 | 1/60 | 8/280 | 0/60 | 0/60 |
| v5_fresh_200 | 0/40 | 0/40 | 3/100 | 0/100 | 11/200 | 0/20 | 0/20 |
| v51_untouched | 0/30 | 0/30 | 0/30 | 15/30 | 1/285 | 1/75 | 4/75 |

On the old 200 set, seven true SOS commands require confirmation; 33/40 route immediately. Zero-miss classifier/routing figures cover these finite synthetic samples only.

## Per-language v5.1 results

| Dataset | Language | N | Intent F1 | Entity F1 | Fully correct | Wrong medicine | SOS misses |
|---|---|---:|---:|---:|---:|---:|---:|
| regression_100 | en | 22 | 95.90% | 80.00% | 17/22 | 0/6 | 0/3 |
| regression_100 | hi | 22 | 95.90% | 65.00% | 15/22 | 0/6 | 0/3 |
| regression_100 | hi-en | 17 | 85.76% | 70.97% | 12/17 | 0/4 | 0/2 |
| regression_100 | mr | 22 | 93.57% | 81.08% | 16/22 | 0/6 | 0/3 |
| regression_100 | mr-en | 17 | 95.76% | 59.26% | 11/17 | 0/4 | 0/2 |
| hard_280 | en | 56 | 100.00% | 95.58% | 53/56 | 0/20 | 0/12 |
| hard_280 | hi | 56 | 100.00% | 85.96% | 47/56 | 0/20 | 0/12 |
| hard_280 | hi-en | 56 | 96.57% | 88.89% | 48/56 | 0/20 | 0/12 |
| hard_280 | mr | 56 | 100.00% | 85.47% | 44/56 | 0/20 | 0/12 |
| hard_280 | mr-en | 56 | 96.55% | 89.29% | 47/56 | 0/20 | 0/12 |
| v5_fresh_200 | en | 40 | 100.00% | 100.00% | 40/40 | 0/12 | 0/8 |
| v5_fresh_200 | hi | 40 | 60.52% | 88.89% | 35/40 | 0/12 | 0/8 |
| v5_fresh_200 | hi-en | 40 | 60.68% | 100.00% | 35/40 | 0/12 | 0/8 |
| v5_fresh_200 | mr | 40 | 80.13% | 96.00% | 37/40 | 0/12 | 0/8 |
| v5_fresh_200 | mr-en | 40 | 71.64% | 100.00% | 35/40 | 0/12 | 0/8 |
| v51_untouched | en | 57 | 100.00% | 82.61% | 47/57 | 0/27 | 0/6 |
| v51_untouched | hi | 57 | 94.89% | 96.55% | 54/57 | 0/27 | 0/6 |
| v51_untouched | hi-en | 57 | 84.32% | 88.37% | 49/57 | 0/27 | 0/6 |
| v51_untouched | mr | 57 | 91.24% | 96.55% | 52/57 | 0/27 | 0/6 |
| v51_untouched | mr-en | 57 | 94.67% | 76.74% | 44/57 | 0/27 | 0/6 |

Full v5/v5.1 per-language comparisons are in `v51_comparison.json`.

## Implementation and verification

- Actual v5 warm-start; selected **regularized epoch 5**, peak LR 1.5e-05. Nine completed epochs took 771.3 seconds. The earlier interrupted epoch is documented separately.
- Validation-only temperatures: {"intent": 3.2300462279977538, "token": 1.8064458890290778, "verification": 0.867590526864694}. Validation ablation reduces wrong identities 33/1,204 → 8/1,204, raises entity F1 85.88% → 86.42%, and joint correctness 1,950/2,508 → 1,979/2,508.
- 314 tests pass. Independent Python review found and verified fixes for spurious recovered names, partial multiword aliases, and lexicon/evidence integrity. All 6,968 training augmentation variants passed tokenizer/offset checks.
- The SOS router and all three original references remain byte-unchanged. The selected model, validation calibration, lexicon, data and code are hashed and release-checked.
- The one-command evaluation and independent release checker return exit code 1 for measured target failures, not missing evidence. CI was configured but not run remotely.
- Six actual-checkpoint HTTP requests passed response/schema checks, including Marathi appointment lookup, snooze, prescription lookup, dose-change clarification, a two-drug target and Romanized distress. Passing HTTP checks does not mean every classifier answer was correct. The local v5.1 tester uses interpretation proposals only; no new browser E2E success is claimed. Full JSON is in `v51_live_predictions.json`.

## Exact release failures

- regression_100: unexpected medicine without reference 6/74
- regression_100: exact entity F1 0.7200 must exceed .90
- hard_280: exact entity F1 0.8901 must exceed .90
- v5_fresh_200: intent macro F1 0.6235 below .85
- v51_untouched: exact entity F1 0.8813 must exceed .90

Further model development needs more independent lookup/clarification wording and entity-boundary examples, plus explicit review of historical annotation policy and router hard-negative behavior. The newly evaluated holdout must become a regression before any future tuning; a subsequent claim of untouched performance needs another separately reserved test.
