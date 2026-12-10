# Saarthi Care — MuRIL v5.2

Multilingual healthcare command understanding for English, Hindi, Marathi, Hindi–English and Marathi–English. The model proposes an intent, source-aligned entities and a safety route. It does not execute medication updates, share locations, send alerts or place emergency calls.

**Status: supervised development candidate. The production release gate is blocked.**

## Download the runnable project

[Download the full v5.2 project with checkpoints](https://github.com/KenGonsalves/SAARTHI_CARE/releases/download/v5.2-dev/Saarthi_Care_MuRIL_v5_2.zip) · [Development release](https://github.com/KenGonsalves/SAARTHI_CARE/releases/tag/v5.2-dev) · [SHA-256 checksum](Saarthi_Care_MuRIL_v5_2.sha256)

The ZIP contains the selected v5.2 checkpoint, calibration, required historical checkpoints, source, datasets, evaluation evidence and test reports. Large checkpoint binaries are release assets; they are not tracked in Git. The Google MuRIL base/tokenizer is downloaded on first use unless already cached.

## Run locally

Extract the release ZIP and open its `Saarthi_Care_MuRIL_v5_2/Saarthi_MuRIL` folder. Use Python 3.12:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/bin/python predict_v52_release.py "माझी डॉक्टरांची भेट कधी आहे?"
.venv/bin/python serve_ui.py --model model_v52 --port 8769
```

Open http://127.0.0.1:8769 on the same computer. This is a local tester, not a hosted public application.

## Measured results

On the final untouched, synthetic 200-command holdout:

| Metric | v5.1 | v5.2 |
|---|---:|---:|
| Intent macro F1 | 89.91% | 94.50% |
| Exact-match entity F1 | 86.34% | 88.30% |
| Intent and all entities correct | 160/200 | 168/200 |
| Immediate hard-negative SOS false alarms | 10/20 | 4/20 |

Across all six evaluated sets, hybrid SOS misses are **0/203**, medication lookup intent accuracy is **135/135**, and wrong medicine targets are **0/581** medicine-bearing commands. The neural model alone still misses 3/203 SOS requests. **454 tests pass.**

The >90% exact entity F1 target is not met on the final holdout. Four hard-negative false alarms and older regression failures remain. Synthetic text results do not establish clinical readiness or real-speaker performance. Candidate A's initial failed evaluation and candidate B's separate holdout are both preserved.

[Detailed readiness report](READINESS.md) · [All measured metrics](COMPARISON.json) · [Final failure CSV](Saarthi_MuRIL/reports/v52_release/failures/v52_final_untouched_200.csv) · [Independent verification](Saarthi_MuRIL/reports/v52_release_independent_verification.md)

## Repository layout

- `Saarthi_MuRIL/`: inference, training, synthetic data generators, datasets, local UI, unit tests and reports.
- `Saarthi_MuRIL/README_v52.md`: full implementation and evaluation protocol.
- `Saarthi_MuRIL/model_v52/`: checkpoint metadata, calibration and frozen evidence; weights are in the release ZIP.
- `BUNDLE_MANIFEST.json`: checksums for the complete release bundle, including binary assets.

To rerun the full release evaluation, use the extracted release ZIP:

```sh
.venv/bin/python evaluate_v52_release.py
.venv/bin/python evaluate_v52_release.py --verify-only reports/v52_release/evaluation.json
```

GitHub Actions runs the unit tests and then verifies the full frozen release bundle against its pinned checksum. The release-gate job currently fails intentionally on seven measured metric failures. It must not be bypassed or presented as passing. The source-only clone supports the unit tests; model inference and release verification require the full bundle.

## Project

Saarthi Care is a final-year Computer Engineering project at St. Francis Institute of Technology by Revati Ubhare, Ken Gonsalves, Kunaal Wakchaure and Brett Pimenta, under the guidance of Dr. Pradnya Sawant. This repository currently contains the MuRIL NLU work; the proposed prescription OCR workflow is a separate module.
