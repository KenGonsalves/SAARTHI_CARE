# MuRIL v5.1 measured evaluation

Classifier scores and safety-routing coverage are separate. A confirmation route is not a completed emergency intervention.
Both the 100-command and 280-command sets are development-exposed regressions for v5. References are unchanged. The old 200 is now exposed; v51_untouched was frozen before training.

## regression_100

| Metric | Measured |
|---|---:|
| Intent macro F1 | 93.43% |
| Exact-match entity F1 | 72.00% (TP/pred/gold 63/93/82) |
| Full intent + entity accuracy | 71/100 (71.00%) |
| Wrong medicine identity (legacy action-only scope) | 0/21 |
| Wrong medicine identity (all medicine-bearing intents) | 0/26 |
| Unexpected medicine when reference has none | 6/74 |
| Medication boundary errors | 1/21 |
| Missing medicine targets | 0/21 |
| Medication action or span errors | 1/21 |
| Classifier SOS misses | 0/13 |
| Classifier hard-negative SOS false positives | 1/18 |
| NORMAL_FLOW SOS misses | 0/13 |
| Immediate hard-negative false positives | 0/18 |
| Routed to SOS confirmation | 2/100 |
| Any user confirmation required | 64/100 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 95.90% | 80.00% | 17/22 | 0/3 | 0/3 | 0/6 | 1/22 |
| hi | 95.90% | 65.00% | 15/22 | 0/3 | 0/3 | 0/6 | 0/22 |
| hi-en | 85.76% | 70.97% | 12/17 | 0/2 | 0/2 | 0/4 | 0/17 |
| mr | 93.57% | 81.08% | 16/22 | 0/3 | 0/3 | 0/6 | 1/22 |
| mr-en | 95.76% | 59.26% | 11/17 | 0/2 | 0/2 | 0/4 | 0/17 |

## hard_280

| Metric | Measured |
|---|---:|
| Intent macro F1 | 98.67% |
| Exact-match entity F1 | 89.01% (TP/pred/gold 255/293/280) |
| Full intent + entity accuracy | 239/280 (85.36%) |
| Wrong medicine identity (legacy action-only scope) | 0/60 |
| Wrong medicine identity (all medicine-bearing intents) | 0/100 |
| Unexpected medicine when reference has none | 0/180 |
| Medication boundary errors | 0/60 |
| Missing medicine targets | 0/60 |
| Medication action or span errors | 0/60 |
| Classifier SOS misses | 0/60 |
| Classifier hard-negative SOS false positives | 6/60 |
| NORMAL_FLOW SOS misses | 0/60 |
| Immediate hard-negative false positives | 1/60 |
| Routed to SOS confirmation | 8/280 |
| Any user confirmation required | 208/280 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 95.58% | 53/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| hi | 100.00% | 85.96% | 47/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| hi-en | 96.57% | 88.89% | 48/56 | 0/12 | 0/12 | 0/20 | 4/56 |
| mr | 100.00% | 85.47% | 44/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| mr-en | 96.55% | 89.29% | 47/56 | 0/12 | 0/12 | 0/20 | 4/56 |

## v5_fresh_200

| Metric | Measured |
|---|---:|
| Intent macro F1 | 62.35% |
| Exact-match entity F1 | 96.77% (TP/pred/gold 60/64/60) |
| Full intent + entity accuracy | 182/200 (91.00%) |
| Wrong medicine identity (legacy action-only scope) | 0/20 |
| Wrong medicine identity (all medicine-bearing intents) | 0/60 |
| Unexpected medicine when reference has none | 0/140 |
| Medication boundary errors | 0/20 |
| Missing medicine targets | 0/20 |
| Medication action or span errors | 0/20 |
| Classifier SOS misses | 0/40 |
| Classifier hard-negative SOS false positives | 3/100 |
| NORMAL_FLOW SOS misses | 0/40 |
| Immediate hard-negative false positives | 0/100 |
| Routed to SOS confirmation | 11/200 |
| Any user confirmation required | 109/200 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 100.00% | 40/40 | 0/8 | 0/8 | 0/12 | 0/40 |
| hi | 60.52% | 88.89% | 35/40 | 0/8 | 0/8 | 0/12 | 0/40 |
| hi-en | 60.68% | 100.00% | 35/40 | 0/8 | 0/8 | 0/12 | 0/40 |
| mr | 80.13% | 96.00% | 37/40 | 0/8 | 0/8 | 0/12 | 5/40 |
| mr-en | 71.64% | 100.00% | 35/40 | 0/8 | 0/8 | 0/12 | 6/40 |

## v51_untouched

| Metric | Measured |
|---|---:|
| Intent macro F1 | 93.89% |
| Exact-match entity F1 | 88.13% (TP/pred/gold 193/213/225) |
| Full intent + entity accuracy | 246/285 (86.32%) |
| Wrong medicine identity (legacy action-only scope) | 0/75 |
| Wrong medicine identity (all medicine-bearing intents) | 0/135 |
| Unexpected medicine when reference has none | 0/150 |
| Medication boundary errors | 4/75 |
| Missing medicine targets | 1/75 |
| Medication action or span errors | 7/75 |
| Classifier SOS misses | 0/30 |
| Classifier hard-negative SOS false positives | 0/30 |
| NORMAL_FLOW SOS misses | 0/30 |
| Immediate hard-negative false positives | 15/30 |
| Routed to SOS confirmation | 1/285 |
| Any user confirmation required | 232/285 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 82.61% | 47/57 | 0/6 | 0/6 | 0/27 | 0/57 |
| hi | 94.89% | 96.55% | 54/57 | 0/6 | 0/6 | 0/27 | 1/57 |
| hi-en | 84.32% | 88.37% | 49/57 | 0/6 | 0/6 | 0/27 | 0/57 |
| mr | 91.24% | 96.55% | 52/57 | 0/6 | 0/6 | 0/27 | 0/57 |
| mr-en | 94.67% | 76.74% | 44/57 | 0/6 | 0/6 | 0/27 | 0/57 |

## Release decision

See `release_gate.json` for the independently recomputed, fail-closed release decision.
Passing a finite synthetic regression suite does not establish production clinical safety or real-speaker accuracy. The v5 model and UI return proposals; they do not change care records, send alerts or place calls.
