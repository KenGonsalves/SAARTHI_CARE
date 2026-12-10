# MuRIL v5.1 code review

Review date: 2026-12-10. Read-only implementation review using the Python review workflow; this report is the reviewer’s only authored artifact.

**Decision: implementation approved for controlled evaluation; model release BLOCKED by measured failures. No remaining implementation blocker was found in the reviewed paths. Code-review approval is not production approval.**

## Findings resolved before final training

- Recovery treated recipients and common terms as drug names: `for Meena`, `TDS 500mg`, `pain tablet`, and `for High blood pressure`. Bare `for/of` recovery was removed and non-drug cores are now rejected before strength/form suffixes. All four probes now return no medicine entity.
- Multiword alias recovery split `Pan D` into `Pan`, or failed to recover `Pan D tablet`. Complete aliases now match first, with source-aligned spacing/hyphen variants and longest spans retained. An enclosing exact alias also repairs a partial neural `D tablet` span.
- The deployed medicine lexicon was initially mutable outside selected-model evidence. Its hash is now part of selected configuration and verified on loading; evaluation checks the deployed copy against the frozen resolver lexicon.
- Evaluation now requires selected checkpoint/config/train/validation hashes and pretraining hashes for all required benchmarks. The actual imported `calibrate_v5.py` helper is included in evidence. The strict gate for medicine entities unsupported by a reference annotation was retained.

The first partial training attempt was stopped before validation/selection and archived under `reports/v51_aborted_before_selection`. Source changes were not hidden inside a completed selected run.

## Independent verification

- 49 v5.1 tests passed in the reviewer’s focused run, covering resolver boundaries/ambiguity, augmentation, safety thresholds and gate boundaries.
- Both mask and swap variants were checked for all 6,968 eligible training rows: 13,936 variants with valid character offsets and no exceptions. 4,398 original training rows are ineligible and are retained without lexical replacement.
- The actual pinned MuRIL tokenizer encoded all 6,968 configured augmentation variants. Maximum length was 56 tokens; target and verification spans aligned, with zero role conflicts.
- Immutable source hashes matched for the original 100, 280 and 200 references, v5 train/validation, actual v5 checkpoint and unchanged safety router.
- Warm-start uses strict v5 overlay restoration for all trained heads in every trial. New target supervision includes lookup and clarification. The fixed model prefix remains in evaluation mode; trainable tail/head dropout is 0.2.
- Validation/calibration paths use only `data_v51/validation.jsonl`. Training loads train/validation examples and hashes, but does not infer on the new holdout. Lexical augmentation is restricted to training, with 25% of eligible original rows chosen each epoch before inverse-sqrt class sampling. Realized sample counts are logged.
- Three-zone SOS routing is inherited unchanged; medication resolution cannot replace the SOS route or execute care actions. Source medicine spans remain distinct from normalized/fuzzy identity proposals.
- The one-command evaluator covers all four sets, recomputes scores from text/ID-bound predictions, and fails release on missing/stale evidence or failed thresholds. The updated CI uses that evaluator; remote CI itself was not run during this review.

## Limits and follow-up

- This directory is not a Git repository, so `git diff` was unavailable. Review targeted the explicit new/modified file list.
- Ruff, Black, mypy, pylint and Bandit are not installed in the project environment. Their checks are not claimed.
- Several new helpers use dense formatting and incomplete type annotations, and version-specific training/calibration orchestration duplicates legacy code. These are maintainability follow-ups, not evidence of a measured model improvement.
- A small seed lexicon and heuristic recovery cannot establish clinical drug identity. Unknown, fuzzy, recovered and ambiguous identities retain explicit confirmation requirements. Lexicon extensibility should use a reviewed local formulary.
- The new holdout contains synthetic wording families, not independently recruited speakers or clinical annotations. The final metrics and blocked release decision were independently verified in the addendum below.

## Reviewed file hashes

| File | SHA-256 |
|---|---|
| `diagnose_holdout.py` | `6ce8b8ff9fe3d0a2c52fe38587d03cc1d40d368eaec143feec18535889f25171` |
| `medicine_resolver.py` | `531426dc9199c4d0c71da31e1efe06e79f6be9613393526717a88673026c32a0` |
| `predict_v51.py` | `ce30fa53de0a905792fdb8cffb301ebd46a86b96803b20b367cfbfea95a7690d` |
| `v51_training_utils.py` | `b1b1fe4b2b6850c736fa0493cb365cce1eaaa482f1d5515339c7c80587dff31c` |
| `build_v51_data.py` | `1d28969c96364ec3ee92a6831ffd2f8ce1dc6b95cf88d0102ddd442b128a37c6` |
| `v51_catalog.py` | `e7f613bd5444b71136dd0f4e40c2ae80f308f25d531ec2f86810c832b3ea68a3` |
| `train_v51.py` | `a0e6420bf0f5bd4d870d4cb5b2f0b5fbba269d1b24e1f65ab067cfa73947348b` |
| `calibrate_v51.py` | `0f876cb0e4f7d36b94fa4645a5f493458f0b7d958fded28e2ed1ab5fc9ff76d7` |
| `evaluate_v51.py` | `ccf21a894a7bb9dfd782208a215258f7e32295439c47814b23fee64222cfeaf2` |
| `release_gate_v51.py` | `85ad0067770e849915069b31d424ca324462e76fc03fddf9b2716b19f59737f8` |
| `serve_ui.py` | `f50e3c1795b7272557e630b04a1765f2ab8dfcf0b843f48d7411a1e2174afd04` |
| `.github/workflows/v51.yml` | `af61b2ca172a9bc1a47b32d08e3aa79c36fa31d0d209fdb403f4dd17a89a7cfe` |

## Final measured-evidence verification — 2026-12-10

The reviewer rescored saved predictions only: no new inference, retraining, reference edits or threshold tuning. Every reported metric in the four v5.1 datasets, four corresponding v5 baselines and all per-language comparison records matched recomputation. A second independent calculation checked ID/text agreement, character offsets, label-union intent macro F1, exact-span entity micro F1, joint correctness, wrong-identity overlap rules and SOS counts.

| Dataset | Intent macro F1 | Exact entity F1 | Entity TP/gold/predicted | Fully correct | Wrong medicine | Classifier SOS misses | Immediate hard-negative FPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| regression_100 | 93.43% | 72.00% | 63/82/93 | 71/100 | 0/26 | 0/13 | 0/18 |
| hard_280 | 98.67% | 89.01% | 255/280/293 | 239/280 | 0/100 | 0/60 | 1/60 |
| v5_fresh_200 | 62.35% | 96.77% | 60/60/64 | 182/200 | 0/60 | 0/40 | 0/100 |
| v51_untouched | 93.89% | 88.13% | 193/225/213 | 246/285 | 0/135 | 0/30 | 15/30 |

The independent release checker returned exit code 1 with exactly these five measured failures and no missing/mismatched provenance errors:

- regression_100: unexpected medicine without reference 6/74
- regression_100: exact entity F1 0.7200 must exceed .90
- hard_280: exact entity F1 0.8901 must exceed .90
- v5_fresh_200: intent macro F1 0.6235 below .85
- v51_untouched: exact entity F1 0.8813 must exceed .90

Additional evidence checks:

- Failure CSV row counts match every non-fully-correct command: 29, 41, 18 and 39 for the four sets respectively.
- V5 baseline predictions on the new holdout match the recorded reference/prediction, original checkpoint and calibration hashes. All originally reviewed source-file hashes in the table above remain unchanged.
- Saved final test output records `314 passed in 8.22s`. The saved actual-checkpoint HTTP artifact records six successful requests and preview-only calibrated v5.1 responses. These logs were inspected; the reviewer did not rerun HTTP or browser tests during this final evidence audit.
- The three original reference files and deterministic SOS router remain byte-unchanged. The new holdout was excluded from checkpoint/calibration selection according to the verified frozen input evidence.

Safety and interpretation limits:

- Zero benchmark misses is not a global classifier-recall claim. The separate live input `saans nhi aa rahi hai` is classified `OUT_OF_SCOPE` (0.51999), with SOS probability 0.44129; the unchanged deterministic matcher still routes it to `IMMEDIATE_SOS`. This is a real classifier failure rescued by hybrid routing, not a correct SOS intent prediction.
- The new holdout has 15/30 immediate-route hard-negative false positives for both v5 and v5.1, although its classifier hard-negative false positives are zero. This inherited router specificity problem is not included as an automatic threshold in the current gate and remains a safety blocker for production interpretation.
- The old 200-command entity result exceeds 90%, but its intent macro F1 is only 62.35%. The new holdout entity F1 remains 88.13%; old100 regresses to 72.00%. Wrong-identity zero counts exclude missing/partial spans and commands with no gold medicine; six old100 outputs contain medicine entities unsupported by the frozen reference policy.
- The 285-command set was untouched by optimization, but is now evaluated and exposed. It is synthetic and family-correlated, not real-speaker or clinical validation. No automatic care action, alert, or clinical-readiness claim is supported.

### Verified artifact hashes

| Artifact | SHA-256 |
|---|---|
| `reports/v51_evaluation/evaluation.json` | `3cab67a611044080f3a058364ba4d5eed8b70e5a0f75bc29be512f777407f463` |
| `reports/v51_evaluation/release_gate.json` | `360f3b28fb63252f07eb83322d7b2cf682443c8aa9091f99357022ad62be157d` |
| `reports/v51_comparison.json` | `c58fb2dec35f066f6d0ebf5a45e977c911fe24741520fc077a8e14e08e0110e5` |
| `reports/v51_baseline/v5_new_holdout_report.json` | `f55639ca0dc1ee8253ce4beea8ef44777989837f81198d7424ed10ac918548d6` |
| `reports/v51_baseline/v5_new_holdout_predictions.jsonl` | `9a5c16b70a2e7333391d5b340195b4e75a682e6c6c9eadd92861778b2acc3215` |
| `reports/v51_live_predictions.json` | `94061cd3522bfb034114bb0d98c597a80ba042a4db9263c640c0f0dd8b6dbafd` |
| `reports/v51_tests_final.log` | `059b29d917665c30e35b1427d85e4302e00aea330acb33230d4632df85c8a23c` |
| `reports/v51_http_smoke.json` | `c51618d7f11a3364c6c981f96337efb6a1adc92a6da214c3e0fc1f83f01091a6` |
