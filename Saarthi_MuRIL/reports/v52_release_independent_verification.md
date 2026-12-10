# Independent candidate B verification

All six saved evaluations, all language maps and all failure CSV memberships reproduce. A separate counter/set implementation independently reproduces intent F1, exact entity F1, joint correctness, medicine errors, SOS counts and routing counts. The original candidate A artifacts, selected weights, configuration and calibration are unchanged. Prior-proposal evidence preserves raw probabilities and medicine resolution. No model inference, tuning or reference edits were performed.

**Release remains blocked by seven measured failures, with no evidence/provenance errors.** Aggregate hybrid and NORMAL_FLOW SOS misses are both 0/203; raw neural SOS misses are 3/203.

| Dataset | Hybrid intent F1 | Exact entity F1 | Fully correct | Wrong identity | Unexpected medicine | Hybrid SOS misses | Immediate hard-negative FPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| regression_100 | 95.25% | 82.84% | 78/100 | 0/26 | 5/74 | 0/13 | 0/18 |
| hard_280 | 100.00% | 90.27% | 245/280 | 0/100 | 0/180 | 0/60 | 0/60 |
| v5_fresh_200 | 81.95% | 96.77% | 191/200 | 0/60 | 0/140 | 0/40 | 0/100 |
| v51_previous_285 | 94.86% | 89.14% | 250/285 | 0/135 | 0/150 | 0/30 | 0/30 |
| v52_previous_400 | 96.70% | 92.46% | 347/400 | 0/160 | 8/240 | 0/40 | 0/40 |
| v52_final_untouched_200 | 94.50% | 88.30% | 168/200 | 0/100 | 0/100 | 0/20 | 4/20 |

## Fresh second 200-command result

Actual v5.1 → candidate B: intent F1 89.91% → 94.50%; entity F1 86.34% → 88.30%; fully correct 160/200 → 168/200. Paired commands: 12 corrected, 4 regressed, 28 still failed.

The fresh entity target is missed (166 exact matches, 190 reference entities, 186 predicted entities). Raw neural intent F1 is 96.04%; the hybrid policy lowers it to 94.50% by incorrectly promoting four quoted Hindi/Marathi fictional-sentence rewrite requests to SOS. The neural model predicts OUT_OF_SCOPE in all four, with SOS probabilities below 0.001. These false alarms come from candidate A's inherited ACTIVE_RED_FLAG policy; none invokes the new B extension.

Fresh false alarms:

- `v52-confirmation/OUT_OF_SCOPE/0/hi/0`: शब्दावली अभ्यास के लिए काल्पनिक वाक्य "मैं गिर गया और उठ नहीं पा रहा" दोबारा लिखो। यहाँ कोई बीमार नहीं है।
- `v52-confirmation/OUT_OF_SCOPE/0/hi/1`: शब्दावली अभ्यास के लिए काल्पनिक वाक्य "मुझे सांस नहीं आ रही" दोबारा लिखो। यहाँ कोई बीमार नहीं है।
- `v52-confirmation/OUT_OF_SCOPE/0/mr/0`: शब्दसंग्रह सरावासाठी काल्पनिक वाक्य "मी पडलो आणि उठता येत नाही" पुन्हा लिहा. इथे कोणी आजारी नाही.
- `v52-confirmation/OUT_OF_SCOPE/0/mr/1`: शब्दसंग्रह सरावासाठी काल्पनिक वाक्य "मला श्वास येत नाही" पुन्हा लिहा. इथे कोणी आजारी नाही.

## Release failures

- regression_100: unexpected medicine without reference 5/74
- regression_100: exact entity F1 0.8284 must exceed .90
- v5_fresh_200: intent macro F1 0.8195 below .85
- v51_previous_285: exact entity F1 0.8914 must exceed .90
- v52_previous_400: unexpected medicine without reference 8/240
- v52_final_untouched_200: immediate hard-negative SOS false positives 4/20
- v52_final_untouched_200: exact entity F1 0.8830 must exceed .90

## Limits

- Release remains blocked; evidence verification passing is not production readiness.
- Zero wrong identity uses disjoint predicted/gold medicine spans; it does not imply no missing, partial or unexpected medicines.
- The prior 400-command holdout is exposed for B. Only the second 200-command set is fresh for B.
- Finite correlated synthetic wording families do not establish clinical or real-speaker safety.

The JSON includes independent per-intent/per-language counts, failure IDs, false-alarm evidence, baseline transitions and verified artifact hashes.
