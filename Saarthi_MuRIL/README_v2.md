# Saarthi Care MuRIL v2

This checkpoint interprets Whisper transcripts in English, Hindi, Marathi, Hindi–English and Marathi–English. It proposes a care intent and marks phrases such as a medicine name, time or caregiver in the source text. The Flutter interface and FastAPI care service can use the output to prototype clarification, review and confirmation workflows. The package includes a preview route with no care actions or alert delivery.

The model follows the voice workflow and evaluation plan in Chapters 3–5 of the project report and slides 14–18 of the presentation. Prescription extraction and medicine catalogue comparison use separate workflows.

## Run the development preview

The recorded training runs used Python 3.12 and PyTorch 2.7.1 on CPU. For a CPU-only PyTorch install, install PyTorch from its CPU index first.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
python -m pip install -r requirements.txt
python predict.py "snooze the reminder for Velmora for ten minutes" "अगली दवा कौन सी है"
```

The first run fetches the pinned Google MuRIL base checkpoint (about 910 MiB). The supplied trained weights load on top of that model. If the base is already downloaded, add `--base /path/to/muril-base-cased`. The base revision is recorded in `model_v2/config.json`.

For a FastAPI integration, create one instance at service startup and reuse it for requests.

```python
from predict import SaarthiMuRIL

interpreter = SaarthiMuRIL()
proposal = interpreter.predict_many(["snooze the reminder for Velmora for ten minutes"])[0]
```

The result contains an intent, uncalibrated score, spans and a development next step. Offsets use zero-based Python Unicode positions with an exclusive end. Blank or over-128-token inputs raise a value error. Offer the user a retry or the direct touch control in these cases.

| Preview | Care service responsibility |
| --- | --- |
| Medicine Taken, Skip or Snooze | Resolve a single active reminder for the authorised patient and confirm the medicine and action in the interface. Ask which dose when the target remains ambiguous. |
| Medication or appointment lookup | Validate the patient and access rights before retrieving a record. |
| Wellness check-in | Review the proposed wellness entry with the user. |
| Location sharing | Verify the recipient, current consent and location status. |
| SOS | Offer the confirmation UI or direct SOS control. Keep touch SOS independent of speech and model inference. |
| Clarify or out of scope | Ask for a more specific command or show the supported functions. |

Entity labels are `MEDICINE`, `DATE`, `TIME`, `DURATION`, `WELLNESS`, `CAREGIVER` and `LOCATION`. Spoken place names are text spans. GPS and permission state come from the app.

## Training and data

| Split | Examples | Purpose |
| --- | ---: | --- |
| Train | 4,159 | Fit intent and span extraction with multilingual synthetic commands |
| Validation | 972 | Select a checkpoint using intent, entity and joint exact metrics |
| Template test | 371 | Evaluate held-out template wording |
| First challenge | 64 | Diagnose the first model and track changes |
| Fresh challenge | 100 | Independently authored after the initial training run and held out of all training and checkpoint selection |

Version 2 starts from version 1 and further tunes the top four MuRIL encoder layers and the joint intent and entity heads. The new examples include varied names, product-name suffixes, distracting medicines, family relationship terms, times, location descriptions, wellness expressions, and non-actionable SOS wording. Medication templates mark the requested medicine span and leave distractors unlabelled. The intent head uses the CLS token and masked mean. The entity head predicts BIO spans.

The first generator builds the original data partitions. The second generator expands training and validation only. Each template group stays in one split, exact normalized commands are checked for cross-split matches, and fictional medicine-name families are grouped by split where generated. The final challenge contains independently authored cases. The package includes JSONL data, editable templates and predictions linked to examples by ID.

To reproduce both runs from the packaged generators:

```bash
python generate_data.py
python train.py --device cpu
python build_hard_data.py
python train.py --device cpu --data data_v2 --output model_v2 \
  --warm-start model/tuned.safetensors --batch-size 24 --encoder-lr 1.2e-5 \
  --tune-epochs 5 --release-holdout
```

Use `--device cuda` on a compatible GPU. V2 selected epoch 5 on the validation set. The original model hash and training parameters are in `model_v2/config.json`.

## Measured results

| Held-out set and metric | Version 1 | Version 2 |
| --- | ---: | ---: |
| Fresh challenge intent macro F1 | 84.1% | 93.9% |
| Fresh challenge exact-span entity F1 | 32.5% | 56.4% |
| Fresh challenge intent and all entity spans correct | 25.0% | 42.0% |
| Template test intent macro F1 | 91.5% | 93.2% |
| Template test exact-span entity F1 | 96.9% | 94.4% |
| Template test intent and all entity spans correct | 86.3% | 86.0% |

On the fresh challenge, V2 misclassified 2 of 18 explicitly negative SOS utterances as SOS and missed 1 of 13 SOS requests. It made an intent or medicine-target error on 14 of 21 curated medication-response commands. Classification and entity errors count model outputs. The preview sends no alerts and writes no patient records.

The checkpoint is ready for supervised development testing of transcript interpretation. Keep confirmation and direct touch controls in the app. Real Whisper transcripts, held-out speakers, current care context and physical-device alert behaviour require separate evaluation before automatic execution. The supplied metrics measure synthetic text only.

Read `model_v2/metrics.json` for exact counts, language breakdowns, confusion and error examples. `model_v2/release_references.jsonl` contains the held-out commands. The prediction logs for both versions are scored against the same references.

Base checkpoint and license [Google MuRIL base cased](https://huggingface.co/google/muril-base-cased).
