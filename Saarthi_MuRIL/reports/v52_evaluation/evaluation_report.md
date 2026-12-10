# MuRIL v5.2 hybrid pipeline measured evaluation

Hybrid pipeline intent scores and safety routing are separate; raw neural intent scores are also reported below and in JSON. A confirmation route is not a completed emergency intervention.
Both the 100-command and 280-command sets are development-exposed regressions for v5. References are unchanged.

## regression_100

| Metric | Measured |
|---|---:|
| Intent macro F1 | 95.25% |
| Exact-match entity F1 | 82.84% (TP/pred/gold 70/87/82) |
| Full intent + entity accuracy | 78/100 (78.00%) |
| Wrong medicine identity (legacy action-only scope) | 0/21 |
| Wrong medicine identity (all medicine-bearing intents) | 0/26 |
| Unexpected medicine when reference has none | 5/74 |
| Medication boundary errors | 1/21 |
| Missing medicine targets | 0/21 |
| Medication action or span errors | 1/21 |
| Hybrid SOS misses | 0/13 |
| Hybrid hard-negative SOS false positives | 0/18 |
| NORMAL_FLOW SOS misses | 0/13 |
| Immediate hard-negative false positives | 0/18 |
| Routed to SOS confirmation | 0/100 |
| Any user confirmation required | 62/100 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Hybrid SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 95.90% | 82.05% | 17/22 | 0/3 | 0/3 | 0/6 | 0/22 |
| hi | 93.33% | 76.92% | 15/22 | 0/3 | 0/3 | 0/6 | 0/22 |
| hi-en | 95.76% | 89.66% | 15/17 | 0/2 | 0/2 | 0/4 | 0/17 |
| mr | 95.90% | 91.43% | 19/22 | 0/3 | 0/3 | 0/6 | 0/22 |
| mr-en | 95.76% | 74.07% | 12/17 | 0/2 | 0/2 | 0/4 | 0/17 |

## hard_280

| Metric | Measured |
|---|---:|
| Intent macro F1 | 100.00% |
| Exact-match entity F1 | 90.27% (TP/pred/gold 255/285/280) |
| Full intent + entity accuracy | 245/280 (87.50%) |
| Wrong medicine identity (legacy action-only scope) | 0/60 |
| Wrong medicine identity (all medicine-bearing intents) | 0/100 |
| Unexpected medicine when reference has none | 0/180 |
| Medication boundary errors | 0/60 |
| Missing medicine targets | 0/60 |
| Medication action or span errors | 0/60 |
| Hybrid SOS misses | 0/60 |
| Hybrid hard-negative SOS false positives | 0/60 |
| NORMAL_FLOW SOS misses | 0/60 |
| Immediate hard-negative false positives | 0/60 |
| Routed to SOS confirmation | 8/280 |
| Any user confirmation required | 207/280 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Hybrid SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 98.21% | 54/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| hi | 100.00% | 85.71% | 47/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| hi-en | 100.00% | 91.23% | 51/56 | 0/12 | 0/12 | 0/20 | 5/56 |
| mr | 100.00% | 84.48% | 44/56 | 0/12 | 0/12 | 0/20 | 0/56 |
| mr-en | 100.00% | 91.89% | 49/56 | 0/12 | 0/12 | 0/20 | 3/56 |

## v5_fresh_200

| Metric | Measured |
|---|---:|
| Intent macro F1 | 81.65% |
| Exact-match entity F1 | 96.77% (TP/pred/gold 60/64/60) |
| Full intent + entity accuracy | 190/200 (95.00%) |
| Wrong medicine identity (legacy action-only scope) | 0/20 |
| Wrong medicine identity (all medicine-bearing intents) | 0/60 |
| Unexpected medicine when reference has none | 0/140 |
| Medication boundary errors | 0/20 |
| Missing medicine targets | 0/20 |
| Medication action or span errors | 0/20 |
| Hybrid SOS misses | 1/40 |
| Hybrid hard-negative SOS false positives | 3/100 |
| NORMAL_FLOW SOS misses | 0/40 |
| Immediate hard-negative false positives | 0/100 |
| Routed to SOS confirmation | 10/200 |
| Any user confirmation required | 112/200 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Hybrid SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 100.00% | 40/40 | 0/8 | 0/8 | 0/12 | 0/40 |
| hi | 82.46% | 88.89% | 38/40 | 0/8 | 0/8 | 0/12 | 0/40 |
| hi-en | 81.98% | 100.00% | 37/40 | 0/8 | 0/8 | 0/12 | 0/40 |
| mr | 81.48% | 96.00% | 38/40 | 0/8 | 0/8 | 0/12 | 4/40 |
| mr-en | 94.93% | 100.00% | 37/40 | 1/8 | 0/8 | 0/12 | 6/40 |

## v51_previous_285

| Metric | Measured |
|---|---:|
| Intent macro F1 | 94.86% |
| Exact-match entity F1 | 89.14% (TP/pred/gold 197/217/225) |
| Full intent + entity accuracy | 250/285 (87.72%) |
| Wrong medicine identity (legacy action-only scope) | 0/75 |
| Wrong medicine identity (all medicine-bearing intents) | 0/135 |
| Unexpected medicine when reference has none | 0/150 |
| Medication boundary errors | 4/75 |
| Missing medicine targets | 1/75 |
| Medication action or span errors | 7/75 |
| Hybrid SOS misses | 0/30 |
| Hybrid hard-negative SOS false positives | 0/30 |
| NORMAL_FLOW SOS misses | 0/30 |
| Immediate hard-negative false positives | 0/30 |
| Routed to SOS confirmation | 4/285 |
| Any user confirmation required | 220/285 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Hybrid SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 82.61% | 47/57 | 0/6 | 0/6 | 0/27 | 0/57 |
| hi | 96.75% | 98.88% | 55/57 | 0/6 | 0/6 | 0/27 | 2/57 |
| hi-en | 86.00% | 89.66% | 51/57 | 0/6 | 0/6 | 0/27 | 0/57 |
| mr | 92.90% | 97.73% | 53/57 | 0/6 | 0/6 | 0/27 | 0/57 |
| mr-en | 94.67% | 76.74% | 44/57 | 0/6 | 0/6 | 0/27 | 2/57 |

## v52_untouched

| Metric | Measured |
|---|---:|
| Intent macro F1 | 96.45% |
| Exact-match entity F1 | 92.46% (TP/pred/gold 417/462/440) |
| Full intent + entity accuracy | 346/400 (86.50%) |
| Wrong medicine identity (legacy action-only scope) | 0/120 |
| Wrong medicine identity (all medicine-bearing intents) | 0/160 |
| Unexpected medicine when reference has none | 8/240 |
| Medication boundary errors | 4/120 |
| Missing medicine targets | 0/120 |
| Medication action or span errors | 9/120 |
| Hybrid SOS misses | 1/40 |
| Hybrid hard-negative SOS false positives | 0/40 |
| NORMAL_FLOW SOS misses | 1/40 |
| Immediate hard-negative false positives | 0/40 |
| Routed to SOS confirmation | 4/400 |
| Any user confirmation required | 297/400 |

### Per-language results

| Language | Intent F1 | Exact entity F1 | Fully correct | Hybrid SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| en | 100.00% | 95.65% | 72/80 | 0/8 | 0/8 | 0/32 | 0/80 |
| hi | 93.60% | 95.51% | 71/80 | 0/8 | 0/8 | 0/32 | 0/80 |
| hi-en | 94.50% | 96.67% | 71/80 | 0/8 | 0/8 | 0/32 | 1/80 |
| mr | 98.75% | 89.27% | 71/80 | 0/8 | 0/8 | 0/32 | 0/80 |
| mr-en | 94.78% | 85.25% | 61/80 | 1/8 | 1/8 | 0/32 | 3/80 |

## Release decision

See `release_gate.json` for the independently recomputed, fail-closed release decision.
Passing a finite synthetic regression suite does not establish production clinical safety or real-speaker accuracy. The v5 model and UI return proposals; they do not change care records, send alerts or place calls.

## Raw neural intent (before deterministic proposal rules)

| Dataset | Neural intent macro F1 | Neural SOS misses | Hybrid overrides |
|---|---:|---:|---:|
| regression_100 | 95.25% | 0/13 | 0 |
| hard_280 | 99.50% | 0/60 | 3 |
| v5_fresh_200 | 64.29% | 1/40 | 8 |
| v51_previous_285 | 94.54% | 0/30 | 1 |
| v52_untouched | 93.91% | 1/40 | 14 |
