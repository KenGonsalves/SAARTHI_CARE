# Saarthi Care MuRIL v3

Python 3.12 development checkpoint for English, Hindi, Marathi, Hindi–English and Marathi–English care-command interpretation. It returns proposals only. The trained checkpoint was selected exclusively on validation data, then evaluated on the unchanged 100-command release benchmark.

## Browser interface

After installing the requirements in the Python 3.12 environment:

```bash
python serve_ui.py
```

Open **http://127.0.0.1:8765**. Enter a command or choose one of four examples, then click **Run interpretation**. The interface shows the intent, uncalibrated score, highlighted source spans and offsets, confirmation/clarification next step, and copyable raw JSON. `Ctrl+Enter` / `Command+Enter` also runs a command. It binds only to the local computer and adds no dependencies beyond the existing requirements. Stop it with `Ctrl+C`. Use `--port 8766` if 8765 is occupied.

## Command-line setup and inference

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py "माझी डॉक्टरांची भेट कधी आहे?"
python predict.py "Snooze the reminder for Velmora for ten minutes"
```

The first run downloads the pinned Google MuRIL base, approximately 910 MiB, from Hugging Face. This ZIP contains the trained v3 delta and the v2 warm-start delta, not the base model or a virtual environment. V3 resolves the pinned base to a local snapshot before constructing the encoder, preventing the optional Transformers conversion thread that previously lingered during shutdown. `--base /path/to/local/muril-base-cased` also works. After the first successful download, `HF_HUB_OFFLINE=1 python predict.py ...` uses the cache.

Default inference uses `model_v3/config.json`. `--model model_v2` remains available for comparison. Output retains exactly `text`, `intent`, `intent_score`, `entities`, `status`, and `development_next_step`. Entity offsets are zero-based Python Unicode character offsets, with an exclusive end. Scores are uncalibrated softmax values for the selected intent, not validated probabilities of correctness.

## Measured release-benchmark results

| Metric | v1 | v2 | v3 |
|---|---:|---:|---:|
| Intent Macro F1 | 84.1% | 93.9% | 94.2% |
| Exact-Match Entity F1 | 32.5% | 56.4% | 72.4% |
| Intent + All Details Correct / 100 | 25 | 42 | 72 |
| Difficult Medication Errors / 21 | 18 | 14 | 2 |
| SOS False Positives / 18 | 5 | 2 | 1 |
| SOS Misses / 13 | 0 | 1 | 0 |

The benchmark informed the v2 error audit and v3 development priorities, so these are regression results, not an unseen generalization estimate. Original test and release files remain byte-identical. The report includes a separate 321-command synthetic test and the regression on the original template test.

## Reproduce training and final evaluation

```bash
python build_v3_data.py
python train_v3.py
python evaluate_v3.py
```

`train_v3.py` reads training and validation only. It compares two schedules, searches SOS thresholds and medicine-target margins on validation, and freezes checkpoint/config/data hashes in `model_v3/selection_frozen.json`. `evaluate_v3.py` checks those hashes plus the original and novel holdout hashes before running final inference. Non-selected candidate weights are omitted from this ZIP; all candidate validation records and training parameters are included.

The selected run used six epochs, encoder learning rate 1.6e-5, entity-loss multiplier 1.8, mild token-frequency weighting, and explicit distractor-target supervision. The new target head ranks BIO medicine candidates. A validation-selected logit margin of 0.5 is required; ties/non-finite scores preserve ambiguity. The SOS threshold is 0.30 and never suppresses argmax SOS. Selection penalizes a missed SOS five times as much as a false SOS in its safety-cost term.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q tests --cov=v3_decoding --cov=v3_model --cov-report=term-missing
```

59 tests passed (42 model/contract tests and 17 local-interface tests); measured statement coverage is 100% for `v3_decoding.py` and `v3_model.py`. This is not a claim of full-project or end-to-end application coverage.

## Scope and required application behavior

The preview sends no alert, changes no medication record, and shares no location. Medication proposals still require care-service resolution of the authorised patient's active dose and explicit confirmation. Multiple/absent targets ask for clarification. Location requires recipient/consent confirmation. SOS always shows confirmation and a direct control; the direct touch SOS control must remain independent of model inference.

All corpora are synthetic. The archive contains no recorded-speaker identities. New synthetic profile groups and template families are disjoint, but genuine speaker separation and real Whisper/audio performance cannot be established from this package. The remaining release failures include two medicine-boundary errors and one historical Marathi statement misclassified as current SOS. See the report before integrating.

## Files

- `model_v3/tuned.safetensors`, `config.json`: selected trained v3 delta and policy.
- `model_v3/training_history.jsonl`, per-epoch validation files: both training comparisons.
- `model_v2/`: unchanged v2 weights, references and saved v1/v2 predictions.
- `v3_catalog.py`, `build_v3_data.py`, `data_v3/`: split-owned templates, generator and datasets.
- `v3_model.py`, `v3_decoding.py`, `train_v3.py`, `predict.py`: model, decoding, training and inference.
- `reports/evaluation_report.md`: audit, results, regressions, limitations and actual live JSON.
- `reports/v2_audit.json`: inventory of all 37 original files and every saved v2 failure.
- `reports/v3_failures.json`, `reports/evaluation.json`: complete final failures and metrics.
- `reports/final_evaluation_inputs.json`: selection and code/data integrity evidence.
- `reports/live_predictions.json`: actual four-command CLI output.
- `README_v2.md`, original generators, data and training scripts: retained historical sources.
- `serve_ui.py`, `ui/index.html`: local browser tester, with no care-service side effects.
- `LICENSE-MuRIL`: supplied Apache 2.0 base-model license.
