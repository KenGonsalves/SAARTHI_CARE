# Saarthi Care MuRIL v5.2

V5.2 adds auditable hybrid intent decisions, scoped emergency-context rules and conservative entity-boundary cleanup to an actual v5.1 warm-start. The final candidate-B results are in `reports/v52_release/`. Candidate A and its initial failed safety evaluation remain in `reports/v52_evaluation/`. Proposals do not execute medication updates, share locations or send alerts. The strict release gate remains authoritative; targets are not performance claims.

## Files and behavior

- `safety_router_v52.py`: separates explicit educational, fictional and resolved-event context from real current distress. The historical `safety_router.py` is unchanged. Current active red flags route immediately. Model/context disagreement goes to confirmation; confident model output is not silently discarded.
- `intent_policy_v52.py`: proposes SOS for active red flags, distinguishes stored prescription retrieval from reported doses, snoozes and advice questions, and corrects unambiguous noncurrent emergency context. It must preserve separate current tasks in mixed statements.
- `entity_refiner_v52.py`: trims instruction suffixes and temporal prepositions, merges adjacent wellness fragments, and rejects vague medicine placeholders. Experimental date/time injection was worse on validation and is disabled in deployment.
- `predict_v52.py`: exposes `neural_intent`, `neural_intent_score`, `intent_policy_reason` and `intent_score_source`, in addition to the existing proposal schema. `intent` is a **hybrid pipeline proposal**. Its `intent_score` remains the calibrated neural probability of that proposed label; a deterministic rule never fabricates a high probability. Consumers must honor `safety_route` separately from that score.
- `v52_catalog.py`, `build_v52_data.py`: add diverse instruction-retrieval, dose-action, wellness, Romanized distress and educational-context families. Names are fictional open-vocabulary slots; all translations/variants stay with their family.
- `train_v52.py`, `calibrate_v52.py`: actual v5.1 warm-start, validation-only checkpoint selection and temperature scaling. The architecture remains the shared MuRIL encoder with intent, BIO, target and verification heads; historical models are preserved.
- `evaluate_v52.py`, `release_gate_v52.py`: score all four old regressions and the new holdout together, including separate raw-neural intent diagnostics and hybrid proposal scores.
- `safety_router_v52_extension.py`, `predict_v52_release.py`: candidate B adds scoped explicit urgent requests and Romanized fall-related immobility. Weights and neural calibration are unchanged. Earlier predictions and raw neural evidence remain inspectable.
- `v52_release_evidence.py`, `evaluate_v52_release.py`: separately freeze candidate B, evaluate all five exposed sets plus the second holdout, and independently rescore the strict release gate.

Medicine lexicon matching and fuzzy candidates remain source-preserving: exact drug text and offsets are not replaced by a different medicine. Unknown/recovered/ambiguous identities require confirmation. The JSON lexicon remains a spelling seed, not an authoritative formulary or a source of dosing advice.

## Evaluation protocol

The old 100, 280, 200 and 285 sets are development-exposed regressions with unchanged references. A new **400-command holdout** was frozen before optimization, covering ten intents, five language groups and twenty wording families. It has 40 SOS requests and 40 emergency hard negatives. It is developer-authored synthetic text, not independently annotated clinical or real-speaker data. Entity slot distributions are narrow; the experiment does not establish robustness to all real names, accents or Whisper errors.

The v5.1 train and validation bytes are preserved as prefixes. New additions contain 1,000 training rows and 210 validation rows; one proposed validation family was quarantined for similarity. Exact and lexical/slot-masked near-duplicate checks run against every prior reserved reference. These heuristics are not proof of semantic independence. Candidate A's 400-command holdout was excluded from its training, rules, threshold and checkpoint selection.

Candidate A met the F1 targets on that set but missed one Romanized SOS request, and also missed one SOS intent on the old 200. Both failures are preserved. Before correcting them, `reserve_v52_confirmation.py` froze a **second 200-command holdout**, with 20 commands per intent, 40 per language, 20 SOS positives and 20 hard negatives, in 20 synthetic wording families. Candidate B adds a separately versioned safety extension without retraining, recalibrating or changing thresholds. The first 400 are now exposed regressions; only the second 200 are an untouched final test for candidate B. Do not combine their freshness claims.

The preliminary boundary-policy comparison uses only the existing v5.1 validation rows and cached logits from its actual selected checkpoint, with policy source hashes recorded. The new training schedules then use the expanded validation split only. Training retains 25% lexical augmentation of eligible medicine rows, inverse-square-root class sampling, 0.2 trainable-path dropout, 0.05 weight decay, cosine decay and 8× SOS-positive cross entropy. Frozen lower-encoder features are cached; the upper four layers and all heads are fine-tuned.

Primary exact entity F1 requires matching source character start, exclusive end and label. Full accuracy means correct final intent and every entity, not successful care execution. The evaluation separately reports the raw neural intent F1 and SOS misses before deterministic corrections; it does not call those corrected pipeline scores pure neural performance.

Release checks fail for a hybrid SOS miss, a normal-flow SOS miss, wrong medicine identity, an unexpected medicine under frozen reference annotations, an immediate hard-negative SOS false positive, intent macro F1 below 85%, or entity F1 not above 90%. Results are saved before a failing exit status. Reference-policy disagreements remain visible and are not relabelled to improve scores.

## Run

Python 3.12 uses the existing `requirements.txt` and `requirements-dev.txt`. No additional model dependency is needed.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python predict_v52_release.py --model model_v52 "माझी डॉक्टरांची भेट कधी आहे?"
.venv/bin/python serve_ui.py --model model_v52 --port 8769
.venv/bin/python evaluate_v52_release.py
.venv/bin/python evaluate_v52_release.py --verify-only reports/v52_release/evaluation.json
```

The pinned MuRIL base is `google/muril-base-cased` revision `afd9f36c7923d54e97903922ff1b260d091d202f`. Use an existing Hugging Face cache or allow its initial download. Frozen candidate B rejects alternate backbone or checkpoint overrides. Packaged overlay weights do not include the frozen encoder/tokenizer. The tester binds to localhost; that address is only accessible on the computer running it.

For a clean experiment copy, preserve frozen `data_v52/`, then run `train_v52.py` and `calibrate_v52.py`. The trainer refuses to overwrite selected models and verifies source/checkpoint/data hashes. Changing deployed code, lexicon or calibration invalidates release evidence and requires a new evaluation. Previously evaluated holdouts must become regressions before any future tuning against their failures.
