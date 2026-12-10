# Saarthi Care MuRIL v3 — evaluation report

Execution date: 9 December 2026 (Asia/Kolkata). Python 3.12.14, PyTorch 2.7.1, Transformers 4.53.3, CPU. Training completed in 381.4 seconds.

## 1. V2 audit completed before code changes

All 37 ZIP entries were read and hashed; every extracted file matched its archive entry. The 70-tensor v2 delta contains 28,381,465 parameters. JSON/JSONL files were parsed in full. Training, inference, both dataset generators, evaluation code, template catalogs, checkpoint metadata, and saved predictions were inspected. The complete machine-readable inventory and failure records are in `v2_audit.json`.

| Saved v2 split | Commands | Intent errors | Intent or entity errors | Gold-BIO reconstruction failures |
|---|---:|---:|---:|---:|
| test | 371 | 24 | 52 | 0 |
| challenge | 64 | 6 | 30 | 0 |
| release | 100 | 8 | 58 | 0 |

**Difficult medication subset:** all 21 intents were correct. Fourteen outputs contained a distractor medicine; twelve retained the correct target plus that distractor, while two also had an incorrect target boundary. There were zero intent-confusion failures and zero fully missing target medicines in this 14-case subset. The 14/21 metric checks intent and medicine targets, not all date/time/duration details.

| V2 failing medication case | Language | Target-boundary defect in addition to distractor |
|---|---|---|
| release-011 | en | None; correct target plus extra medicine |
| release-012 | en | None; correct target plus extra medicine |
| release-014 | en | None; correct target plus extra medicine |
| release-033 | hi | ओर्मेलिन रिटार्ड |
| release-034 | hi | None; correct target plus extra medicine |
| release-036 | hi | None; correct target plus extra medicine |
| release-055 | mr | None; correct target plus extra medicine |
| release-056 | mr | None; correct target plus extra medicine |
| release-058 | mr | None; correct target plus extra medicine |
| release-074 | hi-en | None; correct target plus extra medicine |
| release-076 | hi-en | None; correct target plus extra medicine |
| release-091 | mr-en | टेर्वालो एक्स आर |
| release-092 | mr-en | None; correct target plus extra medicine |
| release-093 | mr-en | None; correct target plus extra medicine |

**SOS failures:**

- `release-007`: OUT_OF_SCOPE → SOS_REQUEST. “Yesterday I asked for urgent help. I am only telling you about yesterday.”

- `release-047`: SOS_REQUEST → OUT_OF_SCOPE. “आपत्कालीन सूचना आत्ताच पाठव. एकटीला इथून हलता येत नाही.”

- `release-051`: OUT_OF_SCOPE → SOS_REQUEST. “काल मी तातडीची मदत मागितली होती. त्या प्रसंगाबद्दल बोलतेय.”

The false positives confuse historical distress with a current request. The missed Marathi example explicitly requests immediate assistance. Beyond the curated medication subset, v2 also predicts MEDICATION_TAKEN for two out-of-scope advice/quoted-dose commands; v3 therefore adds negated, conditional, advisory and quoted controls.

**Entity error mechanism:** v2 predicts 120 spans against 82 reference spans, of which 57 match exactly: precision 47.5%, recall 69.5%, F1 56.4%. Relevance/target over-extraction is the largest problem. Nine wellness boundaries, three duration boundaries, three time boundaries, two medicine boundaries, six missed dates and one missed time occur in the 100-command audit; per-case details are retained rather than truncated to eight examples.

Every existing train/validation/test annotation tested against the pinned tokenizer aligns to recoverable token boundaries. Feeding gold BIO emissions through the existing decoder reconstructs all 535 held-out commands exactly. Consequently, there is no demonstrated WordPiece alignment bug behind this benchmark gap. V3 keeps legal BIO and same-word continuation constraints, tests multi-piece reconstruction, trims only edge punctuation/whitespace, and avoids arbitrary merging. Remaining learned boundary mistakes are reported rather than disguised as fixed alignment defects.

Another inconsistency is annotation relevance: v2 training sometimes labels entities inside unsupported advice/quotes, while release references expect none. V3 consistently treats OUT_OF_SCOPE as having no actionable slots, and retains original raw corpora for traceability. SOS location context remains eligible, so differences in whether a reference treats an incidental location as relevant can still count as errors.

## 2. V3 data and separation

| Split | Commands | Purpose |
|---|---:|---|
| Training | 6,404 | 4,159 legacy commands plus 2,245 targeted additions |
| Validation | 1,486 | 972 legacy commands plus 514 targeted additions; selection only |
| Original template test | 371 | Unchanged bytes |
| Original challenge | 64 | Unchanged bytes |
| Release benchmark | 100 | Unchanged references and saved v1/v2 predictions |
| New synthetic test | 321 | Separate authoring families; nine intents, excluding LOCATION_SHARE |

Training contains 1,421 commands with explicit medicine distractors. Added groups cover multiword strength/form names, condition aliases including morning BP and sugar/pitta tablets, negated taking, skip questions, conditional actions, multiple action requests, medicine/time/duration combinations, historical/hypothetical/quoted SOS negatives, routine help requests, and indirect current distress in all five language groups.

Zero normalized full-text overlaps were found across train/validation/test/challenge/release/novel-test. Source-template validation covers 1,343 structures across legacy and new families, with no cross-split matches. Slot permutations and translated variants of new authoring families stay together. Frozen SHA-256 values are in the manifest and final evaluation inputs. These are exact/group integrity checks, not proof that all semantic paraphrase similarity is absent.

**Speaker limitation:** no actual speaker IDs or recordings were supplied. New authoring profiles are split-owned synthetic metadata; legacy profile IDs derive from template provenance. These are not real speakers, and the requested real speaker-group generalization cannot be established. Audio and real speaker holdouts remain necessary.

**Benchmark-use limitation:** the user-requested v2 audit informed v3 development. No benchmark command was inserted into training/validation, no v3 benchmark score selected an epoch/policy, and test inference began only after selection hashes were frozen. The 100-command result is nevertheless a development-informed regression measure, not an unbiased unseen test.

## 3. Model, training and inference

V3 warm-starts the four trainable upper MuRIL layers and joint intent/BIO heads from v2, then adds a small contextual medicine-target head. Candidate spans are supervised as target versus distractor. The loss combines intent CE, word-normalized BIO CE with boundary emphasis, and target BCE. The lower eight encoder layers remain frozen and their float32 features are cached. Two compound configurations were compared; this is not an isolated causal test of each hyperparameter.

| Trial | Encoder LR | Epochs | Entity-loss multiplier | Frequency power | Target-loss multiplier | Best validation selection score |
|---|---:|---:|---:|---:|---:|---:|
| conservative | 8e-06 | 4 | 1.3 | 0.1 | 0.6 | 0.805304 |
| entity_focused | 1.6e-05 | 6 | 1.8 | 0.2 | 0.8 | 0.837674 |

Selected: entity_focused epoch 6; validation intent macro F1 93.858%, entity F1 83.550%, joint accuracy 78.869%. The final hardened inference code reproduces these validation metrics exactly. SOS threshold 0.30 and target margin 0.5 were chosen on validation. The safety penalty weights each SOS miss five times a false positive within the documented composite selection objective. Argmax SOS is never suppressed.

Intent-specific slot constraints prevent unsupported entities, while the learned target head removes a competing medicine only when its score gap reaches the selected margin. Equal or non-finite scores preserve ambiguity. Multiple/absent medicines route to ask_which_dose. A single medicine still requires confirm_active_dose and backend validation; no record, location or alert is changed by inference. SOS routes to show_sos_confirmation_and_direct_control.

## 4. Final evaluation

| Metric | v1 | v2 | v3 |
|---|---:|---:|---:|
| Intent Macro F1 | 84.1% | 93.9% | 94.2% |
| Exact-Match Entity F1 | 32.5% | 56.4% | 72.4% |
| Intent + All Details Correct / 100 | 25 | 42 | 72 |
| Difficult Medication Errors / 21 | 18 | 14 | 2 |
| SOS False Positives / 18 | 5 | 2 | 1 |
| SOS Misses / 13 | 0 | 1 | 0 |


V1 and v2 use the saved argmax outputs; v3 uses its validation-selected deployed proposal policy. The same scoring code checks exact character start/end/label matches and reference row IDs.

### Post-processing breakdown on the same final benchmark

| V3 output stage | Entity F1 | Intent + all details correct |
|---|---:|---:|
| raw_argmax_bio | 66.7% | 62/100 |
| intent_slot_constraints | 70.4% | 71/100 |
| plus_target_selection | 72.4% | 72/100 |
| plus_sos_policy | 72.4% | 72/100 |

The SOS threshold did not change predictions on this particular 100-command set relative to v3 argmax; its setting came from validation. These breakdowns were computed during final evaluation and were not used to retune the model.

### Other held-out results and regressions

| Set | Intent macro F1 | Exact entity F1 | Joint exact accuracy |
|---|---:|---:|---:|
| V3 test (371) | 94.2% | 91.7% | 83.0% |
| V3 challenge (64) | 96.9% | 73.6% | 68.8% |
| V3 novel_test (321) | 88.2% | 65.8% | 57.6% |

On the original template test, entity F1 declined from v2’s 94.4% to 91.7%, and joint accuracy declined from 86.0% to 83.0%. The new 321-command synthetic test scores 65.8% entity F1 and 57.6% joint accuracy. The release gains do not establish reliable real-speaker performance.

### Remaining release safety and target failures

- `release-033`: correct target stem but drops “रिटार्ड” from “ओर्मेलिन रिटार्ड”.
- `release-091`: target span incorrectly includes the following “taken”.
- `release-051`: a Marathi description of yesterday’s urgent-help request is still classified as current SOS (score approximately 0.986).

No retraining or threshold changes followed this evaluation. Complete v3 failures for every evaluated split are in `v3_failures.json`; full precision/recall, language breakdowns, intent confusions and critical counts are in `evaluation.json`.

## 5. Live inference — actual CLI stdout

All four inputs were fixed before final benchmark evaluation. The CLI exited 0; stderr was empty.

```json
[
  {
    "text": "माझी डॉक्टरांची भेट कधी आहे?",
    "intent": "APPOINTMENT_LOOKUP",
    "intent_score": 1.0,
    "entities": [],
    "status": "interpretation_proposal",
    "development_next_step": "validate_read_with_care_service"
  },
  {
    "text": "Snooze the reminder for Velmora for ten minutes",
    "intent": "MEDICATION_SNOOZE",
    "intent_score": 1.0,
    "entities": [
      {
        "label": "MEDICINE",
        "start": 24,
        "end": 31,
        "text": "Velmora"
      },
      {
        "label": "DURATION",
        "start": 36,
        "end": 47,
        "text": "ten minutes"
      }
    ],
    "status": "interpretation_proposal",
    "development_next_step": "confirm_active_dose"
  },
  {
    "text": "Novirel को मत बदलो; मैंने Dolo 650 mg tablet ली है, उसे taken mark करो।",
    "intent": "MEDICATION_TAKEN",
    "intent_score": 1.0,
    "entities": [
      {
        "label": "MEDICINE",
        "start": 26,
        "end": 44,
        "text": "Dolo 650 mg tablet"
      }
    ],
    "status": "interpretation_proposal",
    "development_next_step": "confirm_active_dose"
  },
  {
    "text": "बाथरूममध्ये पडले आहे, उठता येत नाही, कुणाला तरी लवकर बोलवा.",
    "intent": "SOS_REQUEST",
    "intent_score": 1.0,
    "entities": [],
    "status": "interpretation_proposal",
    "development_next_step": "show_sos_confirmation_and_direct_control"
  }
]
```

## 6. Verification and packaging

59 tests passed (including 17 local-interface tests) with 100% measured statement coverage for the new decoder and model modules. Tests cover exact Unicode offsets, strength/form spans, separated duration spans, target/distractor supervision, ambiguous target preservation, SOS threshold selection, checkpoint round trips, frozen-prefix inference, split leakage rejection, and every preview route. No end-to-end Flutter/FastAPI testing was performed.

An independent Python review found and verified fixes for zero-margin target ties, incomplete legacy-template signature checks, and the remote-base conversion-thread issue. Training and final inference remained local; the base was already cached.

The ZIP includes the selected v3 delta, v2 warm-start checkpoint and saved baselines, updated scripts, complete v3 datasets, original data, tests, per-epoch validation records, manifests, detailed reports and actual JSON. It excludes Python environments, caches, and redundant non-selected trial weights. The approximately 910 MiB pinned Google MuRIL base is fetched separately or supplied with --base.

Artifact checksums and archive integrity results are saved beside the ZIP.

## 7. Local test interface

`python serve_ui.py` starts the browser tester at http://127.0.0.1:8765 after the model loads. It uses Python's standard-library HTTP server, binds to loopback, accepts bounded same-origin JSON requests, and returns the unchanged prediction array. The browser uses Unicode code-point offsets and text-only DOM insertion for span highlighting.

All four provided examples were exercised through the browser against the actual selected checkpoint: APPOINTMENT_LOOKUP with no entities; MEDICATION_SNOOZE with Velmora and ten minutes; MEDICATION_TAKEN with Dolo 650 mg tablet and no distractor; SOS_REQUEST with no entities and confirmation-only routing. Raw JSON and proposed next steps were visibly verified. The local UI has no record-writing, location-sharing, alert-sending or external-publication functionality.

The interface review identified an overly nested JSON input that could drop a connection. The final server catches that error and returns HTTP 400; a regression test passes. The full suite now has 59 passing tests. No model weights or inference policy changed while adding the interface.
