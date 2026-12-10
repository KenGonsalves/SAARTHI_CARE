# Saarthi Care MuRIL v5.2

This is a measured development candidate. **The production release gate is blocked.**

Start with READINESS.md, then Saarthi_MuRIL/README_v52.md. Candidate A and B evidence are both preserved. The final untouched 200 scored 94.50% intent F1, 88.30% exact entity F1 and 168/200 fully correct; SOS misses were 0/20, with 4/20 hard-negative immediate false alarms. Across all six sets hybrid SOS misses were 0/203.

The selected v5.2 weights, calibration, data, scripts and reports are included. Selected v3/v4/v5/v5.1 weights are retained for provenance. Historical unselected trial weights, v2 weights, the virtual environment and the Google MuRIL base/tokenizer cache are excluded. The pinned public base must be available in the Hugging Face cache or downloaded on first use.

Run the local tester with `python serve_ui.py --model model_v52 --port 8769` from Saarthi_MuRIL. The interface executes no care actions. Its localhost link works only on the computer running it.
