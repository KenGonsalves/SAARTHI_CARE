"""V5 checkpoint overlay: unchanged MuRIL heads plus learned medication verification."""
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from train import batches, mask_for, pack
from v3_model import JointMuRILV3, delta_names

VERIFICATION_BIO = (
    "O", "B-ACTION", "I-ACTION", "B-DOSAGE", "I-DOSAGE", "B-FREQUENCY", "I-FREQUENCY",
)


class JointMuRILV5(JointMuRILV3):
    """Keep historical entity labels intact; supervise verification separately."""

    def __init__(self, base: str, tail_layers: int = 4):
        super().__init__(base, tail_layers)
        self.verification = nn.Linear(self.encoder.config.hidden_size, len(VERIFICATION_BIO))

    def verification_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        return self.verification(self.dropout(hidden))


def v5_delta_names(model: JointMuRILV5) -> set[str]:
    return delta_names(model) | {
        name for name in model.state_dict() if name.startswith("verification.")
    }


def warm_start_v4(model: JointMuRILV5, path: Path) -> None:
    """Load every v4 overlay tensor while leaving the new head initialized."""
    weights = load_file(path)
    if set(weights) != delta_names(model):
        raise ValueError("V4 checkpoint keys do not match the inherited architecture.")
    model.load_state_dict(weights, strict=False)


def save_v5(model: JointMuRILV5, path: Path) -> None:
    names = v5_delta_names(model)
    save_file({key: value.detach().cpu().contiguous()
               for key, value in model.state_dict().items() if key in names}, path)


def restore_v5(model: JointMuRILV5, path: Path) -> None:
    weights = load_file(path)
    if set(weights) != v5_delta_names(model):
        raise ValueError("V5 checkpoint keys do not match all four trained heads.")
    model.load_state_dict(weights, strict=False)


@torch.inference_mode()
def collect_v5_raw(model: JointMuRILV5, features: list[dict], batch_size: int,
                   pad_id: int, device: torch.device) -> list[dict]:
    """Retain actual logits for calibration; restore the input row ordering."""
    identifiers = [item["row"]["id"] for item in features]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("Inference feature IDs must be unique.")
    model.eval()
    outputs = {}
    for group in batches(features, batch_size):
        mask = mask_for(group, device)
        prefix = (pack(group, "prefix", 0.0, device).float() if "prefix" in group[0]
                  else model.prefix(pack(group, "ids", pad_id, device), mask))
        hidden = model.tail(prefix, mask)
        intents, emissions = model.heads(hidden, mask)
        roles = model.target_logits(hidden, mask)
        verification = model.verification_logits(hidden)
        for index, item in enumerate(group):
            length = len(item["ids"])
            outputs[item["row"]["id"]] = {
                "intent_logits": intents[index].cpu(),
                "emissions": emissions[index, :length].cpu(),
                "roles": roles[index, :length].cpu(),
                "verification_emissions": verification[index, :length].cpu(),
            }
    return [outputs[identifier] for identifier in identifiers]
