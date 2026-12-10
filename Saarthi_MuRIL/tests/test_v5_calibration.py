"""Calibration is finite, validation-only and bound to the selected checkpoint."""
import hashlib
import json

import pytest
import torch

from calibrate_v5 import calibrate, fit_temperature, load_calibration, temperature_nll


def test_temperature_fit_reduces_overconfidence_without_changing_argmax():
    logits = torch.tensor([[9., 0.], [9., 0.], [9., 0.], [9., 0.]])
    labels = torch.tensor([0, 0, 0, 1])
    temperature = fit_temperature(logits, labels)
    assert temperature > 1
    assert temperature_nll(logits, labels, temperature) < temperature_nll(logits, labels, 1.)
    assert torch.equal(logits.argmax(-1), (logits / temperature).argmax(-1))


def test_ignored_labels_do_not_affect_calibration():
    logits = torch.tensor([[3., 0.], [0., 3.], [50., -50.]])
    labels = torch.tensor([0, 1, -100])
    assert fit_temperature(logits, labels) == pytest.approx(fit_temperature(logits[:2], labels[:2]))
    with pytest.raises(ValueError, match="label"):
        fit_temperature(logits, torch.full((3,), -100))


@pytest.mark.parametrize("changed", ["checkpoint", "validation", "selection", "config"])
def test_loading_calibration_rejects_changed_provenance(tmp_path, changed):
    checkpoint = tmp_path / "tuned.safetensors"; checkpoint.write_bytes(b"checkpoint")
    validation = tmp_path / "validation.jsonl"; validation.write_bytes(b"validation")
    frozen = tmp_path / "selection_frozen.json"; frozen.write_bytes(b"freeze")
    config = tmp_path / "config.json"; config.write_bytes(b"config")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    record = {"temperatures": {"intent": 1., "token": 2., "verification": 3.},
              "checkpoint_sha256": sha(checkpoint), "validation_sha256": sha(validation),
              "selection_frozen_sha256": sha(frozen), "config_sha256": sha(config),
              "fit_split": "validation"}
    path = tmp_path / "calibration.json"; path.write_text(json.dumps(record))
    assert load_calibration(path, checkpoint, validation)["temperatures"]["token"] == 2.
    {"checkpoint": checkpoint, "validation": validation, "selection": frozen, "config": config}[changed].write_bytes(b"changed")
    with pytest.raises(ValueError, match=changed):
        load_calibration(path, checkpoint, validation)


@pytest.mark.parametrize("value", [0., -1., float("nan"), float("inf")])
def test_invalid_temperatures_are_rejected(value):
    with pytest.raises(ValueError, match="temperature"):
        temperature_nll(torch.zeros(1, 2), torch.tensor([0]), value)


def test_calibration_refuses_test_or_regression_input_before_loading_model(tmp_path):
    with pytest.raises(ValueError, match="never a test or regression"):
        calibrate(tmp_path / "model", tmp_path / "regression_100.jsonl")
