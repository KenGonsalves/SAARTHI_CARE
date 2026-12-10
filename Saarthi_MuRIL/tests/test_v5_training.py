"""Safety-weighted loss and auxiliary labels have explicit numerical contracts."""
import hashlib
import json

import pytest
import torch

import train_v5
from train_v5 import annotate_verification, safety_weighted_cross_entropy, verification_loss
from v5_model import VERIFICATION_BIO


def test_sos_positive_has_exactly_eight_times_loss_and_gradient():
    negative = torch.tensor([[0., 0.]], requires_grad=True)
    positive = torch.tensor([[0., 0.]], requires_grad=True)
    fp = safety_weighted_cross_entropy(negative, torch.tensor([0]), sos_index=1)
    fn = safety_weighted_cross_entropy(positive, torch.tensor([1]), sos_index=1)
    fp.backward(); fn.backward()
    assert float(fn.detach()) == pytest.approx(8 * float(fp.detach()))
    assert positive.grad.abs().sum() == pytest.approx(8 * negative.grad.abs().sum())


def test_legacy_rows_have_no_invented_auxiliary_outside_supervision():
    features = [{"row": {"id": "legacy"}, "offsets": [(0, 0), (0, 4), (0, 0)]}]
    annotate_verification(features)
    assert features[0]["verification_tags"].tolist() == [-100] * 3
    logits = torch.randn(1, 3, len(VERIFICATION_BIO), requires_grad=True)
    loss = verification_loss(logits, features[0]["verification_tags"].unsqueeze(0))
    assert loss.item() == 0.
    loss.backward()
    assert logits.grad.abs().sum() == 0.


def test_auxiliary_offsets_preserve_multitoken_action_and_dose():
    row = {"id": "new", "text": "stop 500mg", "verification_entities": [
        {"label": "ACTION", "start": 0, "end": 4, "text": "stop"},
        {"label": "DOSAGE", "start": 5, "end": 10, "text": "500mg"}]}
    features = [{"row": row, "offsets": [(0, 0), (0, 4), (5, 8), (8, 10), (0, 0)]}]
    annotate_verification(features)
    assert features[0]["verification_tags"].tolist() == [-100, 1, 3, 4, -100]


def test_bad_auxiliary_boundary_and_overlapping_labels_fail():
    row = {"id": "bad", "text": "500mg", "verification_entities": [
        {"label": "DOSAGE", "start": 1, "end": 5, "text": "00mg"}]}
    with pytest.raises(ValueError, match="align"):
        annotate_verification([{"row": row, "offsets": [(0, 3), (3, 5)]}])
    row["verification_entities"] = [
        {"label": "DOSAGE", "start": 0, "end": 5, "text": "500mg"},
        {"label": "ACTION", "start": 0, "end": 3, "text": "500"}]
    with pytest.raises(ValueError, match="overlap"):
        annotate_verification([{"row": row, "offsets": [(0, 3), (3, 5)]}])


def test_integrity_rejects_changed_holdout_even_when_manifest_is_rewritten(tmp_path, monkeypatch):
    monkeypatch.setattr(train_v5, "ROOT", tmp_path)
    data = tmp_path / "data_v5"; data.mkdir()
    splits = {}
    for split in ("train", "validation", "fresh_holdout"):
        path = data / f"{split}.jsonl"; path.write_text("changed\n")
        splits[split] = {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    freeze = {"sha256": hashlib.sha256(b"original\n").hexdigest()}
    sidecar = data / "fresh_holdout_frozen.json"; sidecar.write_text(json.dumps(freeze))
    manifest = {"splits": splits, "fresh_holdout_frozen": freeze,
                "fresh_holdout_frozen_sidecar_sha256": hashlib.sha256(sidecar.read_bytes()).hexdigest()}
    (data / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Independent fresh holdout"):
        train_v5.input_integrity(data, tmp_path / "model_v4/tuned.safetensors")


def test_validation_selection_uses_shared_inference_policy(monkeypatch):
    import sys
    from types import SimpleNamespace
    rows = [{"id": "one", "text": "hello", "intent": "OUT_OF_SCOPE", "entities": [], "language": "en"}]
    captured = []
    def apply(raw, feature, temperatures, config):
        captured.append((temperatures, config))
        return {"id": "one", "intent": "OUT_OF_SCOPE", "entities": []}
    monkeypatch.setitem(sys.modules, "predict_v5", SimpleNamespace(apply_v5_raw=apply))
    # Empty entity references have undefined F1 in the historical scorer, so
    # provide the scoring contract explicitly to isolate policy composition.
    monkeypatch.setattr(train_v5, "evaluate", lambda refs, preds: {
        "macro_f1": 1., "entity_f1": 1., "joint_exact_accuracy": 1.,
        "critical_at_argmax": {"missed_sos": {"failures": 0}, "false_sos": {"failures": 0},
                               "medication_response_error": {"rate": 0.}}})
    score, _ = train_v5.validation_score(rows, [{"row": rows[0]}], [{}], {"version": 5})
    assert score == pytest.approx(1.)
    assert captured[0][0] == {"intent": 1., "token": 1., "verification": 1.}


def make_integrity_fixture(root):
    data = root / "data_v5"; data.mkdir()
    legacy = root / "data_v4"; legacy.mkdir()
    checkpoint = root / "model_v4/tuned.safetensors"; checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"actual-v4-overlay")
    sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    selected = {"sha256": {"model_v4/tuned.safetensors": sha(checkpoint)}}
    splits = {}
    for split in ("train", "validation"):
        source = legacy / f"{split}.jsonl"; source.write_bytes(b"legacy\n")
        selected["sha256"][f"data_v4/{split}.jsonl"] = sha(source)
        path = data / f"{split}.jsonl"; path.write_bytes(b"legacy\nnew\n")
        splits[split] = {"sha256": sha(path)}
    (checkpoint.parent / "selection_frozen.json").write_text(json.dumps(selected))
    fresh = data / "fresh_holdout.jsonl"; fresh.write_bytes(b"reserved\n")
    splits["fresh_holdout"] = {"sha256": sha(fresh)}
    frozen = {"sha256": sha(fresh)}
    sidecar = data / "fresh_holdout_frozen.json"; sidecar.write_text(json.dumps(frozen))
    manifest = {"splits": splits, "fresh_holdout_frozen": frozen,
                "fresh_holdout_frozen_sidecar_sha256": sha(sidecar),
                "source_checkpoint_sha256": sha(checkpoint)}
    (data / "manifest.json").write_text(json.dumps(manifest))
    (root / "model_v2").mkdir()
    (root / "model_v2/release_references.jsonl").write_bytes(b"regression\n")
    (legacy / "fresh_holdout.jsonl").write_bytes(b"old-hard-set\n")
    (root / "train_v5.py").write_bytes(b"training code\n")
    return data, checkpoint


@pytest.mark.parametrize("mutation", [None, "checkpoint", "legacy", "prefix"])
def test_input_integrity_binds_real_source_and_preserves_copy_prefix(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(train_v5, "ROOT", tmp_path)
    data, checkpoint = make_integrity_fixture(tmp_path)
    if mutation == "checkpoint":
        checkpoint.write_bytes(b"different-weights")
    elif mutation == "legacy":
        (tmp_path / "data_v4/train.jsonl").write_bytes(b"changed-legacy\n")
    elif mutation == "prefix":
        path = data / "train.jsonl"; path.write_bytes(b"replacement\n")
        manifest = json.loads((data / "manifest.json").read_text())
        manifest["splits"]["train"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (data / "manifest.json").write_text(json.dumps(manifest))
    if mutation is None:
        checks = train_v5.input_integrity(data, checkpoint)
        assert "model_v4/tuned.safetensors" in checks
        assert "data_v5/fresh_holdout_frozen.json" in checks
    else:
        with pytest.raises(ValueError):
            train_v5.input_integrity(data, checkpoint)
