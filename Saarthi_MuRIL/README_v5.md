# Saarthi Care MuRIL v5

Last updated: 2026-12-10.

V5 adds calibrated safety routing and learned medication-qualifier verification to the v4 MuRIL pipeline. It returns interpretation proposals; it does not update care records, share a location, send an alert or place a call. **100% SOS recall and exact-match entity F1 above 90% are release targets, not established performance claims.**

The final full local suite passed **265 tests**; core v5 line coverage is **91%** across tests and actual execution. Training and validation-only calibration completed, but the measured release gate **FAILED**. Read [the measured readiness report](reports/v5_readiness.md) and [full evaluation](reports/v5_evaluation/evaluation_report.md). The fresh 200-command set has 0/40 classifier SOS misses but 15/60 wrong medicine identities across all medicine-bearing intents and 71.53% exact entity F1. The 280-command set reaches 88.30% entity F1; the 100-command regression reaches 74.56%. This is a development candidate, not a production release.

## Module map

| File | Responsibility |
|---|---|
| [v5_model.py](v5_model.py) | Warm-starts every inherited v4 overlay tensor and adds a learned ACTION/DOSAGE/FREQUENCY verification head. Retains raw logits from all heads. |
| [v5_decoding.py](v5_decoding.py) | Valid BIO Viterbi paths, WordPiece continuity, punctuation cleanup and source-aligned span confidence. |
| [safety_router.py](safety_router.py) | Multilingual red flags, scoped context filtering, three-zone SOS routing and medication confirmation reasons. |
| [medication_normalizer.py](medication_normalizer.py) | Canonical action, amount, unit and frequency metadata without rewriting medicine identities or source offsets. |
| [predict_v5.py](predict_v5.py) | Loads a trained v5 checkpoint and bound calibration; decodes entities, resolves medication targets and returns separate routing metadata. |
| [train_v5.py](train_v5.py) | Actual v4 warm-start, immutable input checks, asymmetric SOS loss, auxiliary supervision and validation-only checkpoint selection. |
| [calibrate_v5.py](calibrate_v5.py) | Fits separate intent, entity-token and verification-token temperatures on v5 validation only. |
| [build_v5_data.py](build_v5_data.py), [v5_catalog.py](v5_catalog.py) | Grouped emergency contrasts, ASR-like text variants and complex medication examples. |
| [evaluate_v5.py](evaluate_v5.py), [release_gate_v5.py](release_gate_v5.py) | Exact benchmark scoring, routing diagnostics, evidence verification and failing release assertions. |
| [serve_ui.py](serve_ui.py), [ui/index.html](ui/index.html) | Local tester with actual release identification, routing display and one-tap local SOS acknowledgement. |

The historical `predict.py`, `v3_model.py`, `v3_decoding.py`, v4 checkpoint and frozen datasets remain unchanged. V5 uses separate scripts and `model_v5/`; the legacy inference and UI defaults still select v3 unless an explicit model is supplied.

## Inference and safety contract

The pipeline is: transcript → pinned MuRIL tokenizer → shared encoder and four heads → validation temperature scaling → constrained BIO decoding and learned medicine-target selection → deterministic safety routing → JSON proposal.

`intent` remains the classifier's argmax. `intent_score` is its calibrated probability. The independent `sos_probability` is the calibrated SOS class probability, not the score of whichever intent won. The original `text`, `intent`, `intent_score`, `entities`, `status: "interpretation_proposal"` and `development_next_step` fields remain, with these additions:

- `model_release`, `safety_route`, `sos_probability` and `requires_user_confirmation`;
- `clarification` with reason codes, a question and relevant source spans;
- `red_flags` with original offsets and any suppression reason;
- learned `verification_spans`, separate `normalized_details`, and calibration evidence.

| Condition, in priority order | Route |
|---|---|
| SOS probability ≥ 0.85 **or** an unsuppressed current red flag | `IMMEDIATE_SOS` |
| 0.35 ≤ SOS probability < 0.85 | `CONFIRM_SOS` |
| SOS probability < 0.35, with no current red flag | `NORMAL_FLOW` |

Context filtering affects deterministic matches only. It cannot suppress a probability-driven immediate route. Thus a high model score on a historical statement remains a measurable false positive. Intrinsic negation such as “cannot breathe” or “saans nahi aa rahi” remains positive distress. Bare `kal` does not establish past tense. Explicit denial, resolved events, definitions, hypothetical examples and fictional accounts are filtered with scoped rules; renewed current distress and current emergencies involving another person remain urgent.

The red-flag categories are informed by the emergency-sign descriptions in [MedlinePlus](https://www.medlineplus.gov/ency/article/001927.htm) and the [NHS stroke symptoms page](https://www.nhs.uk/conditions/stroke/symptoms/). The multilingual/phonetic matching rules are development heuristics, not a clinically validated triage system.

`IMMEDIATE_SOS` is a UI routing instruction. `CONFIRM_SOS` displays a one-tap acknowledgement in the local tester; pressing it records only a local preview acknowledgement and sends no alert. Existing medication, wellness and location confirmations remain required. `NORMAL_FLOW` does not authorize an automatic care action.

### Medication verification and offsets

The seven original NER entity types remain unchanged. A separate BIO head learns ACTION, DOSAGE and FREQUENCY spans. Their confidence is the minimum selected-token probability from calibrated emissions, not a fabricated O-tag confidence or a CRF sequence probability.

The medication gate requests confirmation for learned qualifier confidence below the configurable default **0.80**, high-risk actions such as stop/skip/double, or deterministic qualifiers not covered by learned evidence. Regex-only evidence has `confidence: null`. A structured clarification is returned even when the medicine identity itself is clear.

`entities` retain the extracted medicine text and original character offsets. Canonical forms such as `500 mg`, `tablet`, `twice_daily` and `before_food` appear separately in `normalized_details`; these are transcription metadata, not dosing recommendations. Offsets count Python Unicode code points and use exclusive ends. Oversized transcripts are rejected rather than silently truncated past potentially important context.

## Training, calibration and data

The previous decoder already enforced legal BIO transitions. V5 exposes and tests that Viterbi path for both token heads; it does **not** claim a newly added learned CRF. Positive scalar token temperature changes confidence but does not itself repair span boundaries.

Training restores the actual v4 encoder tail, intent, entity and target heads before each schedule. Only the new verification head starts untrained. The fixed schedules use encoder learning rates `3e-6` for three epochs and `7e-6` for four epochs. Selection uses validation results only. Each SOS-labelled example receives **8×** the unreduced intent cross-entropy weight; averaging by example count preserves that loss/gradient ratio. This is a training objective, not a guarantee about measured miss/false-positive rates.

Legacy rows without `verification_entities` are ignored for auxiliary supervision. An explicitly annotated empty list means no qualifier spans. Calibration then minimizes unweighted validation negative log-likelihood independently for the intent, entity-token and verification-token heads. Runtime loading rejects missing, invalid or stale calibration bound to different weights, configuration, validation data or selection evidence.

| Split | Preserved v4 rows | New rows | Total |
|---|---:|---:|---:|
| Training | 8,749 | 1,457 | 10,206 |
| Validation | 1,796 | 512 | 2,308 |
| Reserved v5 safety holdout | 0 | 200 | 200 |

The v5 holdout has **seven correlated wording families, five intents and 40 commands per language**. It includes 40 SOS positives, 100 explicit SOS hard negatives and 20 medication-action target cases. It is a targeted synthetic safety holdout, not broad ten-intent or real-speaker validation.

Translations, contrastive statuses, phonetic/spacing/postposition variants and reversed medicine pairs remain in their owning wording family. New examples cover current self/third-party distress, denial, past/resolved events, informational and fictional mentions, medicine qualifiers and stop/resume/double queries. The data checks found no normalized exact overlap across splits or reserved references and no near-duplicate witnesses under the documented heuristic. All **2,169 new rows** and **4,330 auxiliary spans** passed actual tokenizer alignment checks. See the [data provenance report](reports/v5_data/README.md) and [manifest](data_v5/manifest.json) for grouping, freeze hashes and limitations.

## Run and reproduce

Run these commands from the project directory. Python 3.12 and the existing requirements are used; no external CRF package is needed.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
```

The model requires the pinned `google/muril-base-cased` base revision `afd9f36c7923d54e97903922ff1b260d091d202f`. It downloads on first use unless cached. For inference, `--base /path/to/local/base` accepts an existing local base copy. The tuned checkpoint overlay alone is not the complete frozen encoder/tokenizer.

For an existing trained and calibrated v5 artifact:

```sh
.venv/bin/python predict_v5.py --model model_v5 "माझी डॉक्टरांची भेट कधी आहे?"
.venv/bin/python serve_ui.py --model model_v5 --port 8766
```

Open [the local v5 tester](http://127.0.0.1:8766). It binds to loopback only and does not replace an already running v3 tester.

For a clean experiment copy with the prepared frozen `data_v5/` and no selected `model_v5/` yet:

```sh
.venv/bin/python train_v5.py
.venv/bin/python calibrate_v5.py --model model_v5
.venv/bin/python evaluate_v5.py --model model_v5
.venv/bin/python release_gate_v5.py reports/v5_evaluation/evaluation.json
```

The trainer refuses to overwrite an already selected checkpoint. For another experiment, use a new project copy or a new `--output` model directory and pass that directory to calibration/evaluation. Do not regenerate frozen data or tune against inspected holdout results while claiming an untouched test.

## Evaluation, release gate and CI

The original **100-command** reference and v4 **280-command** hard set are now development-exposed v5 regressions. They remain byte-unchanged. The [nine existing reference-policy review flags](reports/v4_audit/audit_report.md) remain unresolved annotations for human review, including contextual SOS locations, DATE/TIME boundaries and dose-advice intent policy.

Evaluation saves text/ID-bound predictions, complete failure CSVs, per-language metrics, an evidence manifest and a Markdown report under `reports/v5_evaluation/`. Exact entity F1 requires identical `(start, end, label)` spans; partial matches earn no exact credit. Full end-to-end accuracy means classifier intent plus every entity correct, not successful execution of a care action.

Classifier SOS misses, `NORMAL_FLOW` SOS misses, immediate-route false positives, confirmation rates, wrong medicine identities, missing targets and medication boundary/action errors are reported separately. Routing a classifier mistake to confirmation does not convert it into correct intent recognition or 100% classifier recall.

The release gate independently recomputes metrics from saved predictions and verifies code, checkpoint, calibration, original benchmark and pretraining data hashes. Every required set must have eligible examples. It exits nonzero for missing/changed evidence, any classifier SOS miss, any normal-flow SOS miss, any wrong medicine identity across action or lookup/clarification intents, any medicine entity unsupported by the frozen reference annotation, or exact entity F1 **≤ 90%**. `evaluate_v5.py` writes its reports before returning a failed release status, so a nonzero exit can mean a measured target failure rather than an execution error.

[The CI workflow](.github/workflows/v5.yml) runs v5 tests, actual checkpoint evaluation and the release assertions. Provision the selected model, calibration and frozen data through the repository's artifact/LFS mechanism; missing weights are a failure, not a skipped check. CI also needs the pinned base available through cache or download. The workflow uses the official [checkout](https://github.com/actions/checkout) and [setup-python](https://github.com/actions/setup-python) actions with read-only repository permissions.

```sh
.venv/bin/python -m pytest -q tests/test_v5_*.py
```

Passing these finite synthetic checks would still leave real elderly speakers, Whisper errors, accents, household noise, clinical review and end-to-end care-service integration to validate. The current implementation makes no production-ready claim and does not automatically promote v5 over v4.

Browser E2E was blocked by unavailable/expired browser tooling. Actual checkpoint HTTP smoke tests and JavaScript syntax checks passed; a browser screenshot or successful browser journey is not claimed. See [UI verification evidence](reports/v5_ui/browser_test_status.md).
