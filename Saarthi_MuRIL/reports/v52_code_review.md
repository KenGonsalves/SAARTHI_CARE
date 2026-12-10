# v5.2 Python and safety review

Reviewed on 2026-12-10. This is a source and unit-test review before final benchmark inference; it is not production approval.

## Decision

No remaining critical runtime or training-path blocker was found in the reviewed source. The scoped safety changes are frozen for validation and training. Release remains contingent on actual saved predictions, fresh-holdout metrics and a successful release gate; synthetic unit tests cannot establish clinical safety or real-speaker performance.

The reviewer implemented only `safety_router_v52.py` and `tests/test_v52_safety_scope.py`, explicitly at the parent agent's request. That portion is therefore implementation plus review, not a wholly independent review. All other implementation files were read only. No checkpoint was trained or holdout inferred by this reviewer. Historical versions were not edited.

## Fixed safety blockers and verified behavior

- Current, unquoted distress in a separate proposition overrides incidental textbook, translation or fictional context. Tests include English, Romanized Hindi/Marathi and native-script assertions, generic relatives and third parties.
- Direct hypothetical ownership, fictional/quoted symptom statements and negated or resolved symptoms retain suppression. A high neural SOS probability conflicting with explicit noncurrent context requests confirmation instead of immediate escalation.
- Negation is scoped to the current proposition. `No help is available and I cannot breathe` and the shorter `No help and I cannot breathe` remain immediate; `I have no chest pain` remains normal at low neural probability.
- Medication reference is distinguished from asserted symptoms: `Read the instructions for my chest pain medicine` remains noncurrent, while `I have chest pain after taking my medicine` remains immediate.
- Character offsets survive quote masking, and the 0.35/0.85 confidence thresholds and proposal/confirmation behavior are retained. No route executes a care action.
- Prescription retrieval cannot override an actual dose report, advice/change request or snooze. Historical/informational correction cannot erase a separate current medication or location task.
- Automatic temporal recovery remains disabled. Validation-only policy comparison chose the disabled mode; opt-in temporal recovery is not endorsed by this review because negated, distractor and regimen times can be ambiguous.

## Training and evidence checks

The trainer warm-starts the actual selected v5.1 weights, verifies their SHA-256 and writes a separate v5.2 directory. It protects prior model directories, checks the pretraining data/source freeze, requires validation-only policy evidence and binds that evidence to source hashes. Training uses `data_v52/train.jsonl`; selection and calibration use `data_v52/validation.jsonl`. The new 400-command holdout is excluded from optimization and selection. Earlier 100/280/200/285 sets are explicitly exposed regressions, not fresh holdouts.

The v5.1 training/validation byte prefixes are preserved. The manifest records 1,000 training and 210 validation additions, with 12,366 and 2,718 total rows respectively. Family separation, reversed-pair/translation grouping, duplicate quarantine and frozen split hashes were reviewed. Synthetic text and synthetic names do not prove independence from real-world linguistic patterns.

The evaluator independently reports final hybrid intent and original calibrated neural intent. Missing, invalid or nonfinite neural intent evidence now fails closed; it no longer substitutes the hybrid result for the neural result. The saved `intent_score` remains a neural class probability, and metadata identifies the score source. Hybrid SOS table/gate labels were corrected so deterministic rescues cannot be represented as neural classifier successes.

The release verifier binds the actual checkpoint, configuration, calibration, lexicon, references, code and prediction hashes; it recomputes metrics from predictions. It requires all five datasets and checks hybrid SOS misses, normal-flow SOS misses, wrong medicine identity, unexpected medicine, hybrid intent macro F1, immediate hard-negative false positives and exact entity F1. A confirmation route is not counted as an exact successful interpretation.

## Verification run by this reviewer

```
../Saarthi_MuRIL/.venv/bin/python -m pytest -q tests/test_v52_policy.py tests/test_v52_safety_scope.py tests/test_v52_evaluation.py
99 passed in 5.11s
```

Compilation checks passed for the new router, intent policy, entity refiner, inference, trainer, calibration, evaluation and gate modules. `git diff -- '*.py'` could not run because the extracted project is not a Git repository. Ruff, mypy, pylint, Black and Bandit are not installed in the project environment; their analyses are not claimed. The parent independently runs the complete suite.

## Remaining limitations

- The multilingual scope/negation layer is heuristic. Passing the scoped contrast tests does not establish recognition of every new grammar, quotation style, ASR variant, person reference or temporal relation.
- The active red-flag policy can repair raw classifier misses. Both raw and hybrid SOS performance must remain visible in the final report.
- Current-versus-noncurrent ambiguity can still require user confirmation; confirmation is not emergency-service dispatch.
- Final benchmark measurements and release readiness were not available at this review stage. A failed gate must remain a failed gate, even if routing recall improves.

## Reviewed hashes

These hashes identify the exact reviewed snapshot. Any later implementation change requires corresponding review and renewed provenance; the report itself is not a substitute for the trainer/evaluator freeze.

| File | SHA-256 |
|---|---|
| `safety_router_v52.py` | `ed8108800250bf783bf958a38cd02f25271a5756a75df8517c6f6a61d9af0246` |
| `intent_policy_v52.py` | `c11bfe015cdf4aca9ff6d15a4f74200a85caf2875c6529ac3b5014b841b4d4a7` |
| `entity_refiner_v52.py` | `e208c2c1ecd243bc30f254ee761c5b993216c8bd22fd26f8d99bba3e6e28f882` |
| `predict_v52.py` | `d77c643f10c6517d517b8b50cb85781b38899a09492cd734e6379ae2eb745686` |
| `v52_catalog.py` | `23802bca9f59ee22c30d2a2104aef1feecfa6be8f831188c47385370d21e6abd` |
| `build_v52_data.py` | `9de7c17b5a75a9d9e6b90d925f093c2f9b67c9fccdabea3ef4294d9dfdd5e632` |
| `train_v52.py` | `46fbc0c15d38b49e5ea666fbe505604f09480abbb4ab81e421a2d1e3fbbebacc` |
| `calibrate_v52.py` | `16be1732a113df60412c1f4ec7946a2ba653fb3681e14dcf5f66000c216cc016` |
| `evaluate_v52.py` | `4d16ad11a7ab74e172d91f194aeaa18ccf49ec034c58e576979d9ed2fbe9412a` |
| `release_gate_v52.py` | `02b22a5e7b1ecd7cf17aeda5d611b924cee998148ea22a224fe00be055cee68b` |
| `tests/test_v52_policy.py` | `9f5a17952cf7b9d07a4599c06a39465fd5834c3309b2e1c8f31e2f891c827305` |
| `tests/test_v52_safety_scope.py` | `6df8998e34c01829a0323360e99ede34d39c80a665bee0a908c4cb4a13da221c` |
| `tests/test_v52_evaluation.py` | `fc82f106ab1394a7d8a8278d9c1fa05e073aba6cb72b85468541dd109b438c28` |
| `safety_router.py` | `77a3d6ed60764fe7cf882f4667ff45748c7d2f2c988aedf225eb1c4a37b71bd5` |
| `reports/v52_policy_validation.json` | `21981c0bfdddd367187ceb23feb3ea12ee75d9d20273eaf1b2e84bd4ba3fced3` |
| `data_v52/manifest.json` | `5d26493beeee4c835b6f5012a17fac4b3d36c99bb295eab52194ccc07eb513ae` |
| `data_v52/fresh_holdout_frozen.json` | `913987ac2821085dcf3b1c19eb5c8993ce25f22e6659fe315da818353ef77a6d` |

## Comparison-script follow-up — resolved

The comparison script now rejects invalid evidence before baseline inference, binds historical baseline provenance, checks both versions' prediction/reference hashes, and recomputes overall and per-language metrics before rendering. Legitimate metric gate failures remain visible. The source was read and compiled; no baseline inference was run by this reviewer.

`compare_v52.py` SHA-256: `1dc925454cc3751401e19bc7620e716e35bf71266a8afc3f9a4afab0cb141f6c`.

Final saved v5.2 candidate A evidence has now been independently verified across all five datasets. See `v52_independent_verification.json` and `.md`. The gate is blocked by eight measured performance/safety failures, including one fresh-holdout NORMAL_FLOW SOS miss; there are no provenance errors. No policy/model/data changes were made after seeing the holdout.
