# Saarthi Care MuRIL v5 — implementation and measured readiness

**Release decision: BLOCKED.** The modular implementation, trained checkpoint and calibration are complete. The selected model does not meet the medicine-identity and exact-entity release criteria. No thresholds or weights were changed after evaluation.

| Dataset | Intent macro F1 | Exact entity F1 | Intent + all entities | Classifier SOS misses | NORMAL_FLOW SOS misses | Wrong medicine identity, any intent | CONFIRM_SOS routes |
|---|---:|---:|---:|---:|---:|---:|---:|
| regression_100 | 94.77% | 74.56% | 72/100 | 0/13 | 0/13 | 1/26 | 2/100 |
| hard_280 | 95.96% | 88.30% | 234/280 | 0/60 | 0/60 | 0/100 | 7/280 |
| v5_fresh_holdout | 55.83% | 71.53% | 160/200 | 0/40 | 0/40 | 15/60 | 17/200 |

The 100- and 280-command sets are development-exposed regressions. The new 200-command targeted holdout contains seven correlated wording families and five reference intents, with 40 examples per language. Its intent macro F1 uses the union of reference and predicted labels (seven labels), including two unexpected predicted classes. These synthetic measurements do not establish real-speaker or clinical reliability.

## Observed blockers and tradeoffs

- `release-091`: v5 includes the explicitly negated distractor Senvaxa and retains the target span with a trailing `taken`. The legacy action-only wrong-target count is 1/21; the broader all-intent count is 1/26.
- On the fresh targeted holdout, medication lookup is correct on only 4/20 commands. Thirteen lookups become MEDICATION_TAKEN, two become MEDICATION_SNOOZE and one becomes CLARIFY. Wrong medicine identities across all medicine-bearing intents are 15/60; the older action-only counter is 0/20 and would hide these lookup errors.
- Four original regression outputs contain medicine entities where the frozen OUT_OF_SCOPE reference has none: release-021, release-043, release-065 and release-082. The texts do name real-in-text medicines. These are unexpected relative to the reference policy, not proof of an invented drug name; existing annotation-review flags remain unresolved and references were not changed.
- Fresh SOS classifier recall is 40/40, but only 33/40 route immediately; seven require confirmation. Its 17 confirmation routes comprise seven true SOS requests and ten hard negatives.
- On the 280-command set, classifier SOS false positives are 8/220 overall and 7/60 hard negatives. Immediate-route false positives are 2/220 overall and 1/60 hard negatives; seven hard negatives route to confirmation. Recall improvement therefore does not imply uniformly better specificity.
- Compared with the recorded v4 pipeline, the 280-command exact entity F1 improves 86.02% to 88.30%, joint correctness 224/280 to 234/280 and SOS misses 1/60 to 0/60. The 100-command joint result regresses 74/100 to 72/100 and an extra medicine-identity error appears. V4 used its older 0.30 SOS intent override; v5 reports argmax intent separately from calibrated three-zone routing, so this is a pipeline comparison, not identical-policy classifier scoring.

## Reproducibility and checks

- Actual v4 warm-start; selected v5 `targeted` epoch 3, encoder LR 7e-06. Seven total scheduled epochs took 466.6 seconds.
- Checkpoint SHA-256: `8d8df0fd096ad79d1203a73b7d0770cf917bf6476a783b2d186f289a4aad2466`.
- Validation-only temperatures: intent 2.507773, token 1.811007, verification 1.051587. All three validation NLL measurements improved; calibration does not guarantee semantic correctness.
- 265 tests passed in the final full suite. Core v5 line coverage is 91%, including real training, calibration and inference execution as well as unit tests. All 2,169 new data rows passed pinned-tokenizer offset checks.
- The release script independently recomputed the saved predictions and returned exit code 1 for the measured failures. Unit-test success is not release success.
- The initial scorer inherited the action-only identity denominator. Independent review found lookup errors outside that scope. The final scorer adds all-intent identity and unexpected-reference-entity checks. Predictions, router, calibration, weights and references remain identical; `reports/v5_initial_action_scope_evaluation/scoring_source/` retains the two original scorer files with verified original hashes.
- Actual v5 HTTP smoke checks on port 8766 verified all three routes and calibrated interpretation-proposal responses. JavaScript syntax and DOM references passed static checks. Browser E2E remains BLOCKED by unavailable/expired CUA tooling; no browser journey or screenshot is claimed.
- The isolated mock fixture was stopped. The existing v3 tester on port 8765 remains; the explicitly selected v5 development tester runs on port 8766 while this local process remains alive.

## Release failures

- hard_280: exact entity F1 must exceed 90%; measured 88.30%
- regression_100: wrong medicine identities 1/21
- regression_100: any-intent wrong medicine identities 1/26
- regression_100: unexpected medicine without reference 4/74
- regression_100: exact entity F1 must exceed 90%; measured 74.56%
- v5_fresh_holdout: any-intent wrong medicine identities 15/60
- v5_fresh_holdout: exact entity F1 must exceed 90%; measured 71.53%

Full predictions, complete failure CSVs, per-language scores, input hashes and frozen selection evidence are included in the package. The broader medicine identity definition is a predicted MEDICINE span disjoint from every reference MEDICINE span; partial overlaps remain boundary errors.
