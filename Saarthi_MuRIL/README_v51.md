# Saarthi Care MuRIL v5.1

**Measured release decision: BLOCKED.** All 15 original wrong-medicine errors are removed, with zero disjoint wrong medicine identities on all four evaluated sets. Original benchmark SOS misses remain 0/13, 0/60 and 0/40; the new 285-command holdout has 0/30. However, old-200 intent macro F1 is 62.35%, new-holdout entity F1 is 88.13%, and the original 100 entity F1 regresses to 72.00%. See [the measured readiness report](reports/v51_readiness.md) and [complete evaluation](reports/v51_evaluation/evaluation_report.md). The unchanged router has 15/30 immediate hard-negative false positives on the new holdout, and a live Romanized distress example is misclassified but caught by the deterministic layer.

V5.1 is a measured development candidate. A production decision requires the actual evaluation and release gate under `reports/v51_evaluation/`. Passing unit tests does not establish clinical safety. Every result remains an interpretation proposal; no medicine changes or emergency calls are executed.

## Diagnosis and module map

`diagnose_holdout.py` reproduces the frozen v5 200-command results by exact ID/text matching. It writes per-intent precision/recall/F1 and all 15 wrong-medicine cases, with source offsets, to `reports/v51_diagnostics/`. Fourteen cases are non-drug qualifiers tagged as medicine; one retains a distractor. Missing brands alone are a separate metric. Lookup recalled only 4/20 despite 1,053 training examples. The 200 commands are now an exposed regression, not an untouched v5.1 holdout.

| File | Purpose |
|---|---|
| `medicine_resolver.py` | Exact normalized aliases, character bigram/edit/phonetic matching, bounded source-span recovery and all-medication-intent target selection. |
| `resources/medicine_lexicon.json` | Extensible seed names requested by the user. Brand and molecule IDs remain distinct; no therapeutic substitution is inferred. |
| `predict_v51.py` | Actual v5.1 overlay + bound calibration + hybrid source-preserving entity resolution; same v5 SOS router and thresholds. |
| `v51_catalog.py`, `build_v51_data.py` | Split-owned multilingual wording families, open-vocabulary drug slots and new holdout freeze. |
| `v51_training_utils.py`, `train_v51.py` | V5 warm-start, all-intent target supervision, random lexical masking/swapping, regularization and class sampling. |
| `calibrate_v51.py` | Validation-only intent/entity/verification temperature scaling. |
| `evaluate_v51.py`, `release_gate_v51.py` | One-command four-set evaluation and independent score/provenance verification. |
| `.github/workflows/v51.yml` | Unit tests, actual-model evaluation and failing release assertions. Historical v5 workflow is manual-only. |

The repository's entity label is **MEDICINE**, not MEDICATION. The existing seven-label schema is retained. The classifier's argmax intent and calibrated SOS probability remain separate from deterministic routing. `safety_router.py` is byte-unchanged from v5.

## Medicine resolution contract

Source text and Unicode character offsets are authoritative. Gazetteer canonical names are separate metadata; fuzzy matching never replaces transcript text or equates one brand with another drug. Exact aliases include multiword/hyphen variants such as `Pan D` and `Pan-D`. Strength and formulation stay in source spans. A `500 mg` dosage is not changed to another strength.

An unresolved or ambiguous name requires medicine confirmation. Similarity in `[0.72, 0.88)` also requires confirmation, as do near-tied matches, recovered spans and ambiguous target selection. Scores below 0.72 have no gazetteer identity. Standalone verbs, symptoms and frequencies are rejected as drug entities; an unknown genuine-looking neural drug span is retained as unresolved rather than silently discarded. Contextual recovery requires structural medicine evidence, not merely a nearby capitalized word. Lexicon entries, dosage/action cues and suffixes help recover unseen names; recovery itself is not proof of a real marketed medicine.

`requires_medicine_confirmation`, `medicine_resolution`, `rejected_medicine_spans` and `neural_entities_before_resolution` are additive JSON fields. The original output schema and `status: "interpretation_proposal"` remain. The medicine flag also raises `requires_user_confirmation` and adds a structured clarification. SOS routes take priority; no resolver action can suppress an immediate or confirmation SOS route.

A custom JSON lexicon uses `{"medicines":[{"id":"local:example","name":"Example","aliases":["Example spelling"]}]}`. CSV uses `id,name,aliases`, with `|`-separated aliases. Duplicate/ambiguous alias IDs fail loading. Deployment lexicon bytes are hashed into the selected configuration and checked at runtime; changing them requires a new reviewed/evaluated release. The small bundled lexicon is a spelling seed, not an authoritative formulary. Clinical identity should be resolved against the user's approved medication list with human confirmation.

## Data and training protocol

V5 train and validation files remain unchanged byte prefixes in `data_v51/`. New data add 1,160 training examples and 200 validation examples. Split-owned fictional drug vocabularies vary independently of intent. All translations, swapped pairs and close variants share one wording family. Exact overlap and the existing lexical/slot-masked near-duplicate heuristic are checked against all reserved references. Heuristic isolation is not proof of semantic or speaker independence.

The new holdout contains **285 commands, all ten intents and 19 correlated wording families**. One proposed family was quarantined before freezing. It is synthetic, authored in this development session and not independently clinically annotated. Its bytes and creation evidence were frozen before optimization. The three earlier sets (100, 280 and 200 commands) are all development-exposed regressions. No checkpoint, resolver threshold, calibration temperature or training schedule is selected using their predictions.

Training starts from the actual selected v5 checkpoint, including the verification head. Two predeclared schedules use encoder/head peak learning rates of `7.5e-6` and `1.5e-5`, four and five epochs, cosine decay, dropout `0.2`, weight decay `0.05`, and the existing 8× SOS-positive loss. The upper four encoder layers and heads are trainable; the lower frozen encoder prefix is cached in evaluation mode. Dropout therefore applies to the trainable path, not the cached prefix.

Each epoch selects 25% of the 6,968 eligible medicine-bearing training rows for a seeded mask/synthetic-swap variant. Every entity/candidate/verification offset is updated; nested dosage annotations removed with a replaced name are not left dangling. Validation and holdout are never augmented. The cached pool contains distinct synthetic names or `[DRUG_...]` markers, rather than one repeated medicine string. Inverse-square-root class sampling rebalances the epoch distribution; logs report realized per-intent and augmented counts. This is partial rebalancing, not a claim of equal sampled class counts.

All medication intents, including LOOKUP and CLARIFY, now supervise and apply the learned target head. Validation alone selects the checkpoint, then validation alone fits three positive temperatures. An early run was interrupted before its first validation/selection because code review found a partial multiword-alias bug; `reports/v51_aborted_before_selection/` records this. The corrected run restarts from unchanged v5, and the holdout was not evaluated during either run.

## Run

Python 3.12 uses the existing requirements; no new resolver/CRF dependency is needed.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python diagnose_holdout.py
.venv/bin/python predict_v51.py --model model_v51 "माझी डॉक्टरांची भेट कधी आहे?"
.venv/bin/python serve_ui.py --model model_v51 --port 8768
.venv/bin/python evaluate_v51.py --model model_v51
.venv/bin/python release_gate_v51.py reports/v51_evaluation/evaluation.json
```

The pinned `google/muril-base-cased` base revision is `afd9f36c7923d54e97903922ff1b260d091d202f`. Its frozen encoder/tokenizer is downloaded on first use unless cached; the overlay checkpoint alone is not a complete model. `--base` accepts a local base copy for inference.

To reproduce training in a clean experiment copy, use the frozen `data_v51/` and run `train_v51.py` followed by `calibrate_v51.py --model model_v51`. Training refuses to overwrite an already selected checkpoint. Do not regenerate frozen inputs or tune on an inspected holdout while calling it untouched.

## Release gates and measurement limits

The command evaluates the identical 100, 280 and old 200 references plus the new 285-command holdout. It reports intent macro F1, exact entity micro F1, intent-plus-all-entities correctness, all-intent wrong medicine identity, missing/boundary/medication errors, classifier and routing SOS misses, hard-negative false positives and confirmation rates, with per-language breakdowns and complete failure CSVs.

All four sets require zero classifier SOS misses and zero normal-flow SOS misses. The exposed 200 requires intent macro F1 at least 85% and at most two wrong-medicine identities; other sets require zero wrong identities. All sets require exact entity F1 **above** 90%. Unexpected medicines when the frozen reference has none are separately gated. Such annotation-policy differences are reported explicitly rather than silently relabelled or called invented drug names.

The gate recomputes metrics from hashed predictions, verifies selected weights/config/calibration/lexicon/data/code, and fails on missing or stale evidence. Classifier metrics are not replaced by routing coverage; a confirmation is not a correct intent prediction or successful emergency intervention. A finite synthetic zero-miss result does not establish universal or real-speaker SOS recall. Real Whisper transcripts, accents/noise, medication-list integration and clinical review remain separate work.
