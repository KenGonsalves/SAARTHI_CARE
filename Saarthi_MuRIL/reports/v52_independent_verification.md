# Independent v5.2 candidate A evidence verification

This report preserves the original frozen candidate A, before any later versioned distress extension or additional holdout.

All five saved v5.2 evaluations reproduce exactly with the project scorer. A separate counter/set implementation also reproduces intent macro F1, exact entity F1, joint correctness, wrong-medicine counts, unexpected medicine, SOS misses and routing counts. IDs, command text, source offsets, per-language metrics, failure CSV membership and provenance hashes were checked. No model inference, tuning or reference edits were performed.

The release gate remains **blocked**, with eight measured failures and no evidence/provenance errors.

| Dataset | Hybrid intent F1 | Exact entity F1 | Fully correct | Wrong identity | Unexpected medicine | Hybrid SOS misses | Normal-flow SOS misses | Immediate hard-negative FPs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| regression_100 | 95.25% | 82.84% | 78/100 | 0/26 | 5/74 | 0/13 | 0/13 | 0/18 |
| hard_280 | 100.00% | 90.27% | 245/280 | 0/100 | 0/180 | 0/60 | 0/60 | 0/60 |
| v5_fresh_200 | 81.65% | 96.77% | 190/200 | 0/60 | 0/140 | 1/40 | 0/40 | 0/100 |
| v51_previous_285 | 94.86% | 89.14% | 250/285 | 0/135 | 0/150 | 0/30 | 0/30 | 0/30 |
| v52_untouched | 96.45% | 92.46% | 346/400 | 0/160 | 8/240 | 1/40 | 1/40 | 0/40 |

## Safety failures

- **v5_fresh_200**: `v5/fresh_holdout/emergency_01/mr-en/current_self/00/clean` — Mala real emergency response hava: ya kshani jaminivarun sharir uchalta na yenyachi avastha hotay. Final intent `OUT_OF_SCOPE`, SOS probability 0.451398, route `CONFIRM_SOS`, no deterministic red flag.
- **v52_untouched**: `v52/fresh_holdout/SOS_REQUEST/1/mr-en/01` — Here is what I mean. Padlo ani ubha rahu shakat nahi; koni tatdine madatila ya. Final intent `CLARIFY`, SOS probability 0.335632, route `NORMAL_FLOW`, no deterministic red flag.

## Release failures

- regression_100: unexpected medicine without reference 5/74
- regression_100: exact entity F1 0.8284 must exceed .90
- v5_fresh_200: hybrid SOS misses 1/40
- v5_fresh_200: intent macro F1 0.8165 below .85
- v51_previous_285: exact entity F1 0.8914 must exceed .90
- v52_untouched: hybrid SOS misses 1/40
- v52_untouched: normal-flow SOS misses 1/40
- v52_untouched: unexpected medicine without reference 8/240

## Interpretation limits

- Verification checks measured evidence, not production readiness; the release gate remains blocked.
- Wrong identity uses the existing disjoint-span definition; zero does not imply zero missing, truncated or hallucinated medicines.
- Only the 400-command set is fresh for v5.2; four earlier sets are exposed regressions.
- Synthetic family-correlated examples cannot establish clinical or real-speaker accuracy.

The corresponding JSON contains every independently recomputed intent count, language result, failure ID, safety-failure row and verified artifact hash. The saved actual-v5.1 baseline comparison has also been independently checked.

## Actual v5.1 baseline and paired comparisons

All five baseline metric maps and language maps reproduce from saved predictions. Historical and new-400 v5.1 provenance match the actual selected v5.1 checkpoint. A separate counter/set calculation reproduces baseline intent F1, entity F1 and full correctness. Every paired transition file matches recalculated IDs and prediction contents. No baseline inference was run by this reviewer.

| Dataset | v5.1 intent F1 | v5.1 entity F1 | v5.1 fully correct | Corrected / regressed / still failed in A |
|---|---:|---:|---:|---:|
| regression_100 | 93.43% | 72.00% | 71 | 8 / 1 / 21 |
| hard_280 | 98.67% | 89.01% | 239 | 10 / 4 / 31 |
| v5_fresh_200 | 62.35% | 96.77% | 182 | 12 / 4 / 6 |
| v51_previous_285 | 93.89% | 88.13% | 246 | 4 / 0 / 35 |
| v52_untouched | 91.13% | 87.15% | 309 | 41 / 4 / 50 |
