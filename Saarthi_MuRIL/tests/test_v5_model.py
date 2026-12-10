"""Checkpoint overlays must include the trained verification head exactly."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from safetensors.torch import load_file, save_file

from v3_model import JointMuRILV3, save_v3
from v5_model import JointMuRILV5, VERIFICATION_BIO, collect_v5_raw, restore_v5, save_v5, warm_start_v4


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.config = SimpleNamespace(num_hidden_layers=2)
        self.encoder.encoder = nn.Module()
        self.encoder.encoder.layer = nn.ModuleList([nn.Linear(2, 2) for _ in range(2)])
        self.split_layer = 1
        self.intent = nn.Linear(2, 3)
        self.entity = nn.Linear(2, 5)
        self.target = nn.Linear(2, 1)
        self.verification = nn.Linear(2, len(VERIFICATION_BIO))


def test_v4_warm_start_leaves_only_new_head_uninitialized(tmp_path):
    source = TinyModel(); target = TinyModel()
    before = {k: v.clone() for k, v in target.verification.state_dict().items()}
    path = tmp_path / "v4.safetensors"; save_v3(source, path)
    warm_start_v4(target, path)
    assert torch.equal(target.intent.weight, source.intent.weight)
    assert torch.equal(target.target.weight, source.target.weight)
    assert torch.equal(target.encoder.encoder.layer[1].weight, source.encoder.encoder.layer[1].weight)
    assert all(torch.equal(value, before[key]) for key, value in target.verification.state_dict().items())


def test_v5_roundtrip_includes_verification_and_rejects_missing_keys(tmp_path):
    source = TinyModel(); target = TinyModel()
    path = tmp_path / "v5.safetensors"; save_v5(source, path)
    restore_v5(target, path)
    assert torch.equal(target.verification.weight, source.verification.weight)
    weights = load_file(path); del weights["verification.bias"]
    save_file(weights, path)
    with pytest.raises(ValueError, match="keys|parameter"):
        restore_v5(target, path)


def test_v4_warm_start_rejects_a_v5_overlay(tmp_path):
    model = TinyModel(); path = tmp_path / "v5.safetensors"; save_v5(model, path)
    with pytest.raises(ValueError, match="V4 checkpoint keys"):
        warm_start_v4(model, path)


class TinyInference(TinyModel):
    def prefix(self, ids, mask):
        return torch.stack((ids.float(), ids.float() + 1), dim=-1)

    def tail(self, hidden, mask):
        return hidden

    def heads(self, hidden, mask):
        return self.intent(hidden[:, 0]), self.entity(hidden)

    def target_logits(self, hidden, mask):
        return self.target(hidden).squeeze(-1)

    def verification_logits(self, hidden):
        return self.verification(hidden)


def test_raw_collector_retains_logits_and_input_order_not_sorted_batch_order():
    model = TinyInference()
    features = [{"row": {"id": "long"}, "ids": torch.tensor([3, 4, 5])},
                {"row": {"id": "short"}, "ids": torch.tensor([1])}]
    result = collect_v5_raw(model, features, 2, 0, torch.device("cpu"))
    assert result[0]["emissions"].shape == (3, 5)
    assert result[1]["emissions"].shape == (1, 5)
    assert torch.allclose(result[0]["intent_logits"], model.intent(torch.tensor([3., 4.])) )
    assert result[0]["verification_emissions"].shape == (3, len(VERIFICATION_BIO))
    assert result[0]["roles"].shape == (3,)
    features[1]["row"]["id"] = "long"
    with pytest.raises(ValueError, match="unique"):
        collect_v5_raw(model, features, 2, 0, torch.device("cpu"))


def test_new_head_matches_encoder_width_and_verification_labels(monkeypatch):
    def initialize(self, base, tail_layers):
        nn.Module.__init__(self)
        self.encoder = SimpleNamespace(config=SimpleNamespace(hidden_size=3))
        self.dropout = nn.Identity()
    monkeypatch.setattr(JointMuRILV3, "__init__", initialize)
    model = JointMuRILV5("unused-local-fixture")
    assert model.verification_logits(torch.zeros(2, 4, 3)).shape == (2, 4, len(VERIFICATION_BIO))
