# Saarthi Care MuRIL v5.2 — measured development readiness

**Release gate: BLOCKED.** The final untouched set exceeds the 85% intent-F1 target, but does not exceed 90% exact entity F1. Four emergency hard negatives still trigger immediate SOS. Zero hybrid SOS misses is achieved on these finite synthetic evaluations; it is not a clinical safety guarantee.

## Final untouched 200: same references, actual v5.1 and v5.2 checkpoints

| Metric | v5.1 | v5.2 candidate B |
|---|---:|---:|
| Intent macro F1 | 89.91% | 94.50% |
| Exact-match entity F1 | 86.34% | 88.30% |
| Intent + all entities correct | 160/200 | 168/200 |
| Wrong medicine target, all medicine-bearing intents | 0/100 | 0/100 |
| SOS intent misses | 4/20 | 0/20 |
| SOS routed to NORMAL_FLOW | 0/20 | 0/20 |
| Immediate hard-negative false alarms | 10/20 | 4/20 |
| Hard-negative SOS confirmation prompts | 0/20 | 0/20 |
| Any user confirmation | 167/200 | 164/200 |

Entity scoring is exact label + source-character start/end: TP 166, predicted 186, reference 190. Source texts and annotations were not relabelled. Wrong-target scoring uses the existing no-overlap definition; boundary and missing-span errors remain separate. Confirmation is not counted as correct intent/entity extraction or an executed care action.

## All six sets

The five older sets are exposed regressions for candidate B. Only the last row is the final untouched holdout. Each F1 cell is v5.1 → v5.2 hybrid pipeline.

| Dataset | Intent F1 | Entity F1 | Fully correct B | Wrong medicine B | Hybrid SOS misses B | Immediate hard-negative FPs B |
|---|---:|---:|---:|---:|---:|---:|
| regression_100 | 93.43% → 95.25% | 72.00% → 82.84% | 78/100 | 0/26 | 0/13 | 0/18 |
| hard_280 | 98.67% → 100.00% | 89.01% → 90.27% | 245/280 | 0/100 | 0/60 | 0/60 |
| v5_fresh_200 | 62.35% → 81.95% | 96.77% → 96.77% | 191/200 | 0/60 | 0/40 | 0/100 |
| v51_previous_285 | 93.89% → 94.86% | 88.13% → 89.14% | 250/285 | 0/135 | 0/30 | 0/30 |
| v52_previous_400 | 91.13% → 96.70% | 87.15% → 92.46% | 347/400 | 0/160 | 0/40 | 0/40 |
| v52_final_untouched_200 | 89.91% → 94.50% | 86.34% → 88.30% | 168/200 | 0/100 | 0/20 | 4/20 |

Across these sets, hybrid SOS misses and NORMAL_FLOW SOS misses are **0/203**. All **135/135 medication lookup intents** are correct. Wrong medicine targets are **0/581** medicine-bearing commands. Unexpected medicine spans remain on **13/884** commands whose frozen references have no medicine; these are also release failures.

## Neural model versus hybrid rules

| Dataset | Raw neural intent F1 | Raw neural SOS misses | Hybrid overrides | Confirm SOS |
|---|---:|---:|---:|---:|
| regression_100 | 95.25% | 0/13 | 0 | 0/100 |
| hard_280 | 99.50% | 0/60 | 3 | 8/280 |
| v5_fresh_200 | 64.29% | 1/40 | 9 | 7/200 |
| v51_previous_285 | 94.54% | 0/30 | 1 | 4/285 |
| v52_previous_400 | 93.91% | 1/40 | 15 | 2/400 |
| v52_final_untouched_200 | 96.04% | 1/20 | 5 | 0/200 |

The final holdout raw neural intent F1 is **96.04%**, higher than the hybrid result. All four fresh false alarms are Hindi/Marathi quoted fictional-sentence rewrite requests: the neural model predicts OUT_OF_SCOPE at very low SOS probability, but candidate A’s deterministic context rules incorrectly force SOS. The candidate-B Romanized extension did not cause those four alarms. There are **3/203 raw neural SOS misses**; the hybrid rules recover them. Do not describe hybrid zero-miss results as pure neural-model recall.

## Final holdout by language

| Language | Intent F1 | Entity F1 | Fully correct | SOS misses | Immediate hard-negative FPs |
|---|---:|---:|---:|---:|---:|
| en | 100.00% | 92.11% | 37/40 | 0/4 | 0/4 |
| hi | 92.29% | 89.47% | 32/40 | 0/4 | 2/4 |
| hi-en | 92.13% | 90.41% | 34/40 | 0/4 | 0/4 |
| mr | 92.29% | 96.10% | 35/40 | 0/4 | 2/4 |
| mr-en | 94.67% | 72.97% | 30/40 | 0/4 | 0/4 |

## Remaining failures and interpretation

The 32 failed final-holdout commands have one primary cause each: 13 entity boundary/fragmentation errors, 11 intent confusions, 4 missing-entity errors and 4 extra-context-entity errors. The CSV retains expected/predicted text, labels, offsets and all span differences. Marathi–English exact entity F1 is 72.97%, the weakest language slice. For example, `sakali nau` can become `kharach sakali nau`, and `subah nau` can be omitted. Whole wellness descriptions remain vulnerable to splitting or instruction-word bleed.

On the older 200, every lookup is now correct and intent accuracy is 191/200. Macro F1 is only 81.95% because six OUT_OF_SCOPE examples become WELLNESS_REPORT (an absent-reference class that contributes zero F1) and three become SOS_REQUEST. The same scoring rule is retained for all versions. Old-100 reference-policy review flags remain in its CSV; they were not changed to improve scores.

## Two frozen candidates; no hidden holdout reuse

1. Candidate A was genuinely trained from the actual v5.1 checkpoint. Its first new 400-command test was untouched until final evaluation: 96.45% intent F1, 92.46% entity F1, 346/400 fully correct, but one SOS intent/NORMAL_FLOW miss. An old-200 SOS intent also regressed. Those original results and the failed gate are preserved under `reports/v52_evaluation` and independently verified.
2. Before correcting these misses, a different 200-command set was reserved and checked for exact/near duplicates and offset alignment. Candidate B then added scoped urgent-request/fall-immobility patterns with negative/quoted/historical/routine-help tests. The first 400 became an exposed regression.
3. Candidate B reuses the selected trained weights and validation calibration unchanged. Its extension, evaluator, data and parent evidence were frozen before the second test. No further rule, weight, threshold or reference change followed the second holdout results.

Both new sets are developer-authored synthetic data with only 20 correlated wording families each. Translations/variants share families, and heuristic leakage checks are not semantic proof. There are no recorded speakers, Whisper recordings or clinical adjudication in this experiment.

## Training and implementation evidence

- Actual warm-start checkpoint SHA256: `8d6bc5caa14d0aaf03d48aa0d4408879d46ade008018671f5c3f3ef66303a38e`.
- Selected v5.2 checkpoint SHA256: `e760e5f3847913475052bf2441f6c9e121dc46fac1b39fb1b54d634ef4539c66`.
- Training: 12,366 commands; validation: 2,718. Two predeclared schedules (3 epochs at 3e-6, 4 at 7.5e-6); selected generalization epoch 4. Total training 705.0 seconds.
- Upper four MuRIL encoder layers and intent/BIO/target/verification heads trained; dropout 0.2, weight decay 0.05, inverse-sqrt intent sampling, cosine decay, 25% eligible medicine lexical augmentation and 8× SOS-positive loss.
- Validation-only temperatures: intent 3.104105, token 1.825531, verification 0.804020. All three reduce validation NLL.
- 454 unit/contract tests passed. Independent review covers scoped safety behavior and evidence/scoring integrity. Actual HTTP inference exercised the live v5.2 tester; no new browser E2E run is claimed.
- Hybrid overrides retain raw neural labels/scores. Candidate B also retains the full pre-safety proposal when it overrides. No medicine identity is replaced with another drug; no care action executes.

## Strict release gate failures

- regression_100: unexpected medicine without reference 5/74
- regression_100: exact entity F1 0.8284 must exceed .90
- v5_fresh_200: intent macro F1 0.8195 below .85
- v51_previous_285: exact entity F1 0.8914 must exceed .90
- v52_previous_400: unexpected medicine without reference 8/240
- v52_final_untouched_200: immediate hard-negative SOS false positives 4/20
- v52_final_untouched_200: exact entity F1 0.8830 must exceed .90

The evaluator exits nonzero after saving the measured results. CI uses the same strict gate; it is not green. The packaged checkpoint is for supervised development testing, not production release.

## Run and inspect

See `README_v52.md`. The live local tester uses `serve_ui.py --model model_v52 --port 8769` and is available only on this computer. `predict_v52_release.py` is candidate B; `predict_v52.py` preserves candidate A. Full actual live JSON is in `reports/v52_live_predictions.json`.
