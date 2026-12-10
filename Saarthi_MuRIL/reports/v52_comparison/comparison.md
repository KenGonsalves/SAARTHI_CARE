# Saarthi MuRIL v5.2 measured comparison

Each cell shows v5.1 → v5.2. v5.2 intent metrics describe the hybrid proposal pipeline; raw neural intent is reported separately.

| Dataset | Intent macro F1 | Exact entity F1 | Fully correct | Wrong medicine | Hybrid SOS misses | Immediate hard-negative FPs |
|---|---:|---:|---:|---:|---:|---:|
| regression_100 | 93.43% → 95.25% | 72.00% → 82.84% | 71 → 78/100 | 0/26 → 0/26 | 0/13 → 0/13 | 0/18 → 0/18 |
| hard_280 | 98.67% → 100.00% | 89.01% → 90.27% | 239 → 245/280 | 0/100 → 0/100 | 0/60 → 0/60 | 1/60 → 0/60 |
| v5_fresh_200 | 62.35% → 81.65% | 96.77% → 96.77% | 182 → 190/200 | 0/60 → 0/60 | 0/40 → 1/40 | 0/100 → 0/100 |
| v51_previous_285 | 93.89% → 94.86% | 88.13% → 89.14% | 246 → 250/285 | 0/135 → 0/135 | 0/30 → 0/30 | 15/30 → 0/30 |
| v52_untouched | 91.13% → 96.45% | 87.15% → 92.46% | 309 → 346/400 | 1/160 → 0/160 | 1/40 → 1/40 | 28/40 → 0/40 |

## Raw neural model, confirmation and lookup diagnostics

| Dataset | Raw neural intent F1 | Raw neural SOS misses | NORMAL_FLOW SOS misses | Hard-negative confirmations | Lookup correct | Corrected / regressed commands |
|---|---:|---:|---:|---:|---:|---:|
| regression_100 | 95.25% | 0/13 | 0/13 | 0/18 | 5/5 | 8 / 1 |
| hard_280 | 99.50% | 0/60 | 0/60 | 7/60 | 20/20 | 10 / 4 |
| v5_fresh_200 | 64.29% | 1/40 | 0/40 | 4/100 | 20/20 | 12 / 4 |
| v51_previous_285 | 94.54% | 0/30 | 0/30 | 0/30 | 30/30 | 4 / 0 |
| v52_untouched | 93.91% | 1/40 | 1/40 | 0/40 | 40/40 | 41 / 4 |

## Release gate

Passed: **False**

- regression_100: unexpected medicine without reference 5/74
- regression_100: exact entity F1 0.8284 must exceed .90
- v5_fresh_200: hybrid SOS misses 1/40
- v5_fresh_200: intent macro F1 0.8165 below .85
- v51_previous_285: exact entity F1 0.8914 must exceed .90
- v52_untouched: hybrid SOS misses 1/40
- v52_untouched: normal-flow SOS misses 1/40
- v52_untouched: unexpected medicine without reference 8/240

Only the 400-command v5.2 set was newly reserved. All earlier sets are exposed regressions. The new set has 20 correlated synthetic wording families, 40 commands per intent and 80 per language; it is not independent real-speaker or clinical validation.
No references were relabelled, and no thresholds, rules or weights were changed after opening the holdout. Predictions remain confirmation-required proposals and execute no care actions.
