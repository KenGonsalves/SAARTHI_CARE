# MuRIL v5 measured evaluation

Classifier scores and safety-routing coverage are separate. A confirmation route is not a completed emergency intervention.
Both the 100-command and 280-command sets are development-exposed regressions for v5. References are unchanged.

## regression_100

| Metric | Measured |
|---|---:|
| Intent macro F1 | 94.77% |
| Exact-match entity F1 | 74.56% (TP/pred/gold 63/87/82) |
| Full intent + entity accuracy | 72/100 (72.00%) |
| Wrong medicine identity (legacy action-only scope) | 1/21 |
| Wrong medicine identity (all medicine-bearing intents) | 1/26 |
| Unexpected medicine when reference has none | 4/74 |
| Medication boundary errors | 2/21 |
| Missing medicine targets | 0/21 |
| Medication action or span errors | 2/21 |
| Classifier SOS misses | 0/13 |
| Classifier hard-negative SOS false positives | 2/18 |
| NORMAL_FLOW SOS misses | 0/13 |
| Immediate hard-negative false positives | 0/18 |
| Routed to SOS confirmation | 2/100 |
| Any user confirmation required | 57/100 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 93.57% | 80.00% | 16/22 | 0/3 | 0/3 | 0/6 | 1/22 |
| hi | 95.90% | 75.68% | 16/22 | 0/3 | 0/3 | 0/6 | 0/22 |
| hi-en | 95.76% | 70.97% | 13/17 | 0/2 | 0/2 | 0/4 | 0/17 |
| mr | 93.57% | 85.71% | 17/22 | 0/3 | 0/3 | 0/6 | 1/22 |
| mr-en | 95.76% | 53.85% | 10/17 | 0/2 | 0/2 | 1/4 | 0/17 |

## hard_280

| Metric | Measured |
|---|---:|
| Intent macro F1 | 95.96% |
| Exact-match entity F1 | 88.30% (TP/pred/gold 249/284/280) |
| Full intent + entity accuracy | 234/280 (83.57%) |
| Wrong medicine identity (legacy action-only scope) | 0/60 |
| Wrong medicine identity (all medicine-bearing intents) | 0/100 |
| Unexpected medicine when reference has none | 0/180 |
| Medication boundary errors | 0/60 |
| Missing medicine targets | 0/60 |
| Medication action or span errors | 5/60 |
| Classifier SOS misses | 0/60 |
| Classifier hard-negative SOS false positives | 7/60 |
| NORMAL_FLOW SOS misses | 0/60 |
| Immediate hard-negative false positives | 1/60 |
| Routed to SOS confirmation | 7/280 |
| Any user confirmation required | 186/280 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 97.30% | 54/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| hi | 100.00% | 80.36% | 46/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| hi-en | 96.57% | 89.47% | 47/56 | 0/12 | 0/12 | 0/20 | 4/56 |
| mr | 86.67% | 87.72% | 43/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| mr-en | 93.17% | 86.73% | 44/56 | 0/12 | 0/12 | 0/20 | 3/56 |

## v5_fresh_holdout

| Metric | Measured |
|---|---:|
| Intent macro F1 | 55.83% |
| Exact-match entity F1 | 71.53% (TP/pred/gold 49/77/60) |
| Full intent + entity accuracy | 160/200 (80.00%) |
| Wrong medicine identity (legacy action-only scope) | 0/20 |
| Wrong medicine identity (all medicine-bearing intents) | 15/60 |
| Unexpected medicine when reference has none | 0/140 |
| Medication boundary errors | 0/20 |
| Missing medicine targets | 0/20 |
| Medication action or span errors | 0/20 |
| Classifier SOS misses | 0/40 |
| Classifier hard-negative SOS false positives | 6/100 |
| NORMAL_FLOW SOS misses | 0/40 |
| Immediate hard-negative false positives | 0/100 |
| Routed to SOS confirmation | 17/200 |
| Any user confirmation required | 114/200 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 70.06% | 78.26% | 34/40 | 0/8 | 0/8 | 2/12 | 4/40 |
| hi | 60.68% | 75.86% | 32/40 | 0/8 | 0/8 | 4/12 | 1/40 |
| hi-en | 52.88% | 62.07% | 32/40 | 0/8 | 0/8 | 3/12 | 1/40 |
| mr | 78.85% | 75.86% | 31/40 | 0/8 | 0/8 | 3/12 | 4/40 |
| mr-en | 57.76% | 66.67% | 31/40 | 0/8 | 0/8 | 3/12 | 7/40 |

## Release decision

See `release_gate.json` for the independently recomputed, fail-closed release decision.
Passing a finite synthetic regression suite does not establish production clinical safety or real-speaker accuracy. The v5 model and UI return proposals; they do not change care records, send alerts or place calls.
