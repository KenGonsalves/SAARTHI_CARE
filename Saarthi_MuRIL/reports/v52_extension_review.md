# Candidate B extension review

Reviewed 2026-12-10 before candidate B freeze and final inference. No candidate-B holdout rows were read or inferred by this reviewer. Candidate A files, weights, calibration, datasets and evaluation evidence were not edited. Candidate A provenance was independently rechecked against its saved final evaluation and still matches exactly.

## Decision

No remaining critical/high correctness blocker was identified in the bounded extension and evidence paths reviewed. This permits the predeclared frozen evaluation; it is not a production release approval. Candidate A remains a failed attempt with its original measurements intact. Candidate B must pass the same strict gates on five exposed regressions and the separate newly reserved second 200-command holdout.

The reviewer implemented fixes in `safety_router_v52_extension.py`, `predict_v52_release.py` and `tests/test_v52_extension.py` at the parent's explicit request. This is therefore implementation plus review for those files. The root-owned freeze and evaluation modules were read only. No further inference-policy changes are planned after the freeze.

## Concrete issues fixed

- Complete first-person Romanized urgent requests now receive their own proposition scope. A preceding textbook or historical account does not suppress a separate current request.
- An explicit hypothetical condition continues across `and`; the request is not turned into a real imperative merely because a conjunction intervenes.
- Straight single-quoted translation examples and trailing fictional-example frames remain noncurrent. A real person's quoted urgent call without informational ownership remains eligible for urgent routing. Masking preserves original character coordinates.
- Routine urgency tied to app access, password resets, booking, homework or medicine-reminder tasks does not create a deterministic emergency. Leading task context must attach directly to the request, so an earlier unrelated login problem cannot suppress new distress. Existing active medical red flags are never demoted by this additive extension.
- A late SOS override preserves a deep copy of the complete prior output in `pre_safety_proposal`, including intent, entity spans, medicine resolution and raw neural evidence. The final entity list follows the existing SOS label contract. The final intent score remains the calibrated neural SOS probability, never a fabricated rule confidence.
- The release loader verifies the frozen candidate-B evidence before loading weights. Alternate model directories, backbone overrides and alternate checkpoints are rejected. Positive CPU-thread validation was added to the CLI.

## Evidence-path review

`v52_release_evidence.py` binds the immutable selected candidate-A model evidence, extension source, inference source, evaluator, tests, comparison scorer, reservation script, both candidate-A reports and the new reservation metadata/data digest. The root freeze is write-once, and verification recomputes the snapshot. The parent checkpoint and validation calibration remain unchanged.

`evaluate_v52_release.py` requires all six datasets, a matching candidate-B freeze, original reference hashes and saved prediction hashes. Prediction paths must resolve under the report directory and each output must declare `pipeline_candidate: 5.2-B`. It recomputes both overall and per-language scores from text/ID-bound predictions. Raw neural intent remains separately evaluated. Gate failures remain reportable and return a failing exit status. The actual-v5.1 baseline runs only after candidate B evaluation; the reviewer did not run that inference.

## Tests and limits

The new contrast tests first reproduced 10 concrete failures. After fixes:

```
pytest -q tests/test_v52_extension.py tests/test_v52_policy.py tests/test_v52_safety_scope.py tests/test_v52_evaluation.py
140 passed in 2.34s
```

This includes 41 extension tests and 99 previously passing policy/scope/evidence tests. Model-loading tests use mocks and do not load weights or perform holdout inference. Constructor type annotations were the only subsequent implementation edit; the parent reruns the full suite before freezing.

The extracted project has no Git metadata, so `git diff -- '*.py'` is unavailable. Ruff, mypy, pylint, Black and Bandit are absent from its environment; no static-tool results are claimed.

This remains a finite heuristic extension for explicit urgency and Romanized fall/immobility phrasing. It does not guarantee every ASR variant, implicit distress description, quotation style or negation scope. Suppressed extension evidence leaves candidate-A probabilities and routing intact; the extension does not globally rewrite the model's decisions. A passing synthetic suite would not establish clinical or real-speaker safety. Candidate-B measurements were not available at review completion and must be reported separately from candidate A.

## Reviewed source hashes

| File | SHA-256 |
|---|---|
| `safety_router_v52_extension.py` | `7208d9c029a8265bf9ca2ced58b86877c879e518bb282253f64d3c14f6a406fd` |
| `predict_v52_release.py` | `3b73581060ce457967283b197c5b1a29c412b787aa78702329499f65da56234c` |
| `tests/test_v52_extension.py` | `a7329ed9abc534154d8d1d53a44a5cbce73c732c06913fafca67169a479df490` |
| `v52_release_evidence.py` | `a74c728c53a65224932f17c54f1e85bfa43ef12d8e5d50c19a34328ff7299b9f` |
| `evaluate_v52_release.py` | `5565ca58a83c22182eb8ff50d2ca4d84c34fb3fe88d386bdaa05b66f06a72c8d` |
| `compare_v52.py` | `1dc925454cc3751401e19bc7620e716e35bf71266a8afc3f9a4afab0cb141f6c` |

## Final measured evidence

Candidate B final outputs were independently verified after evaluation, without any further code, model, data or threshold changes. All six datasets and the actual-v5.1 fresh baseline reproduce, including language maps and failure CSVs. Candidate A and the weights/calibration remain unchanged. Hybrid and NORMAL_FLOW SOS misses are 0/203, while raw neural misses remain 3/203. The new second-200 entity F1 is 88.30%, with 4/20 immediate hard-negative false alarms from inherited native-script fictional-frame handling. Seven release failures remain; production approval is blocked. Full evidence is in `v52_release_independent_verification.json` and `.md`.
