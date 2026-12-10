"""MuRIL v3: shared intent/BIO heads plus explicit medicine-target supervision."""
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from huggingface_hub import snapshot_download

from train import REVISION, JointMuRIL, batches, decode_entities, mask_for, pack, restore_delta
from v3_decoding import MEDICATION_ACTIONS, choose_intent, clean_span, constrain_entities, select_target


class JointMuRILV3(JointMuRIL):
    def __init__(self, base: str, tail_layers: int = 4):
        # A local snapshot prevents Transformers from launching its optional
        # remote safetensors-conversion thread for this pinned .bin-only base.
        local_base = str(base) if Path(base).is_dir() else snapshot_download(
            repo_id=str(base), revision=REVISION,
            allow_patterns=["config.json", "pytorch_model.bin", "vocab.txt",
                            "tokenizer_config.json", "special_tokens_map.json"],
        )
        super().__init__(local_base, tail_layers)
        size = self.encoder.config.hidden_size
        self.target = nn.Sequential(nn.Linear(size * 2, 128), nn.Tanh(), nn.Linear(128, 1))

    def target_logits(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        pooled = (hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        context = pooled[:, None, :].expand(-1, hidden.shape[1], -1)
        return self.target(torch.cat((hidden, context), dim=-1)).squeeze(-1)

    def warm_start(self, path: Path) -> None:
        restore_delta(self, path)

    def freeze_prefix(self) -> None:
        self.encoder.requires_grad_(False)
        self.encoder.encoder.layer[self.split_layer:].requires_grad_(True)


def delta_names(model: JointMuRILV3) -> set[str]:
    prefixes = ("intent.", "entity.", "target.") + tuple(
        f"encoder.encoder.layer.{layer}." for layer in range(model.split_layer, model.encoder.config.num_hidden_layers)
    )
    return {name for name in model.state_dict() if name.startswith(prefixes)}


def save_v3(model: JointMuRILV3, path: Path) -> None:
    names = delta_names(model)
    save_file({key: value.detach().cpu().contiguous() for key, value in model.state_dict().items() if key in names}, path)


def restore_v3(model: JointMuRILV3, path: Path) -> None:
    weights = load_file(path)
    if set(weights) != delta_names(model):
        raise ValueError("V3 checkpoint keys do not match the architecture.")
    model.load_state_dict(weights, strict=False)


@torch.inference_mode()
def collect_raw(model: JointMuRILV3, features: list[dict], batch_size: int, pad_id: int, device: torch.device) -> list[dict]:
    model.eval()
    outputs = {}
    for group in batches(features, batch_size):
        mask = mask_for(group, device)
        prefix = pack(group, "prefix", 0.0, device).float() if "prefix" in group[0] else model.prefix(pack(group, "ids", pad_id, device), mask)
        hidden = model.tail(prefix, mask)
        intent_logits, entity_logits = model.heads(hidden, mask)
        role_logits = model.target_logits(hidden, mask)
        for item, probs, emissions, roles in zip(group, intent_logits.softmax(-1).cpu(), entity_logits.cpu(), role_logits.cpu(), strict=True):
            length = len(item["ids"])
            outputs[item["row"]["id"]] = {"probabilities": probs, "emissions": emissions[:length], "roles": roles[:length], "decoded": {}}
    return [outputs[item["row"]["id"]] for item in features]


def apply_policy(raw: dict, feature: dict, sos_threshold: float, target_margin: float) -> dict:
    row = feature["row"]
    intent, score = choose_intent(raw["probabilities"], sos_threshold)
    if intent not in raw["decoded"]:
        emissions = constrain_entities(raw["emissions"], intent)
        spans = decode_entities(row["text"], feature["offsets"], feature["word_ids"], emissions)
        entities = [cleaned for span in spans if (cleaned := clean_span(row["text"], span)) is not None]
        medicine_scores = []
        for entity in entities:
            if entity["label"] == "MEDICINE":
                positions = [i for i, (a, b) in enumerate(feature["offsets"]) if b > a and a < entity["end"] and b > entity["start"]]
                medicine_scores.append(float(raw["roles"][positions].mean()))
        raw["decoded"][intent] = entities, medicine_scores
    entities, medicine_scores = raw["decoded"][intent]
    if intent in MEDICATION_ACTIONS:
        entities = select_target(entities, medicine_scores, target_margin)
    return {"id": row["id"], "intent": intent, "intent_score": score, "entities": entities}


def predict_v3_features(model: JointMuRILV3, features: list[dict], batch_size: int, pad_id: int,
                        device: torch.device, sos_threshold: float, target_margin: float) -> list[dict]:
    raw = collect_raw(model, features, batch_size, pad_id, device)
    return [apply_policy(item, feature, sos_threshold, target_margin) for item, feature in zip(raw, features, strict=True)]
