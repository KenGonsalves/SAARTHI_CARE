"""Fine-tune v4 into a separate v5 overlay using validation-only selection."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from evaluation import evaluate
from generate_data import BIO, INTENTS, ROOT, read_rows, write_rows
from train import REVISION, batches, encode, mask_for, pack
from train_v4 import annotate_features, cache_prefix, filter_role_conflicts
from v5_model import (VERIFICATION_BIO, JointMuRILV5, collect_v5_raw,
                      save_v5, warm_start_v4)

TRIALS = (
    {"name": "gentle", "encoder_lr": 3e-6, "epochs": 3, "token_weight": 1.8},
    {"name": "targeted", "encoder_lr": 7e-6, "epochs": 4, "token_weight": 2.0},
)
IGNORE = -100


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def safety_weighted_cross_entropy(logits: torch.Tensor, targets: torch.Tensor,
                                  sos_index: int | None = None,
                                  sos_weight: float = 8.) -> torch.Tensor:
    """SOS-positive errors have eight times the matched-negative loss/gradient.

    Divide by example count, not sum of weights: normalizing by weights would
    cancel the requested asymmetry in a homogeneous SOS batch.
    """
    if not math.isfinite(sos_weight) or sos_weight <= 0:
        raise ValueError("SOS loss weight must be positive and finite.")
    sos_index = INTENTS.index("SOS_REQUEST") if sos_index is None else sos_index
    if not 0 <= sos_index < logits.shape[-1]:
        raise ValueError("SOS index is outside the intent label vocabulary.")
    losses = F.cross_entropy(logits, targets, reduction="none")
    weights = torch.where(targets == sos_index, sos_weight, 1.)
    return (losses * weights).mean()


def annotate_verification(features: list[dict]) -> None:
    """Legacy absence is unknown supervision; explicitly annotated [] means O."""
    label_ids = {label: index for index, label in enumerate(VERIFICATION_BIO)}
    for feature in features:
        row, offsets = feature["row"], feature["offsets"]
        tags = torch.full((len(offsets),), IGNORE, dtype=torch.long)
        if "verification_entities" not in row:
            feature["verification_tags"] = tags
            continue
        for index, (start, end) in enumerate(offsets):
            if end > start:
                tags[index] = 0
        for entity in row["verification_entities"]:
            start, end, label = entity["start"], entity["end"], entity["label"]
            if (f"B-{label}" not in label_ids or not 0 <= start < end <= len(row["text"])
                    or entity.get("text", row["text"][start:end]) != row["text"][start:end]):
                raise ValueError(f"Invalid verification span in {row['id']}.")
            positions = [index for index, (a, b) in enumerate(offsets)
                         if b > a and a < end and b > start]
            if (not positions or offsets[positions[0]][0] != start
                    or offsets[positions[-1]][1] != end):
                raise ValueError(f"Verification span cannot align in {row['id']}: {entity}")
            if any(int(tags[index]) != 0 for index in positions):
                raise ValueError(f"Verification entities overlap in {row['id']}.")
            for number, index in enumerate(positions):
                tags[index] = label_ids[f"{'B' if number == 0 else 'I'}-{label}"]
        feature["verification_tags"] = tags


def verification_loss(logits: torch.Tensor, tags: torch.Tensor) -> torch.Tensor:
    mask = tags != IGNORE
    if not mask.any():
        return logits.sum() * 0.
    return F.cross_entropy(logits[mask], tags[mask])


def input_integrity(data: Path, checkpoint: Path) -> dict:
    """Verify v4 source, copied prefixes and the independent pretraining holdout."""
    if data.resolve() != (ROOT / "data_v5").resolve():
        raise ValueError("Training must use the prepared data_v5 directory.")
    if checkpoint.resolve() != (ROOT / "model_v4/tuned.safetensors").resolve():
        raise ValueError("Training must warm-start the actual v4 checkpoint.")
    manifest_path = data / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    frozen_path = data / "fresh_holdout_frozen.json"
    frozen = json.loads(frozen_path.read_text())
    checks = {}
    for split in ("train", "validation", "fresh_holdout"):
        path = data / f"{split}.jsonl"
        actual = sha256(path)
        if actual != manifest["splits"][split]["sha256"]:
            raise ValueError(f"Prepared {split} data has changed.")
        checks[str(path.relative_to(ROOT))] = actual
    if (frozen["sha256"] != sha256(data / "fresh_holdout.jsonl")
            or manifest["fresh_holdout_frozen"] != frozen
            or manifest["fresh_holdout_frozen_sidecar_sha256"] != sha256(frozen_path)):
        raise ValueError("Independent fresh holdout freeze does not match prepared data.")
    previous_path = ROOT / "model_v4/selection_frozen.json"
    previous = json.loads(previous_path.read_text())
    for split in ("train", "validation"):
        original = ROOT / "data_v4" / f"{split}.jsonl"
        key = str(original.relative_to(ROOT))
        if sha256(original) != previous["sha256"][key]:
            raise ValueError(f"Original v4 {split} differs from its frozen selection.")
        if not (data / f"{split}.jsonl").read_bytes().startswith(original.read_bytes()):
            raise ValueError(f"V4 {split} must be an unchanged byte prefix.")
        checks[key] = sha256(original)
    actual_checkpoint = sha256(checkpoint)
    if (actual_checkpoint != previous["sha256"]["model_v4/tuned.safetensors"]
            or actual_checkpoint != manifest["source_checkpoint_sha256"]):
        raise ValueError("Actual v4 checkpoint differs from frozen source provenance.")
    for path in (checkpoint, manifest_path, frozen_path, previous_path):
        checks[str(path.relative_to(ROOT))] = sha256(path)
    # These two inspected sets are regressions, never selected/trained against.
    for name in ("model_v2/release_references.jsonl", "data_v4/fresh_holdout.jsonl"):
        checks[name] = sha256(ROOT / name)
    checks["train_v5.py"] = sha256(ROOT / "train_v5.py")
    return checks


def validation_score(rows: list[dict], features: list[dict], raw: list[dict],
                     config: dict) -> tuple[float, dict]:
    # Import only after setup; inference and training share one policy function.
    from predict_v5 import apply_v5_raw
    temperatures = {"intent": 1., "token": 1., "verification": 1.}
    predictions = [apply_v5_raw(value, feature, temperatures, config)
                   for value, feature in zip(raw, features, strict=True)]
    metrics = evaluate(rows, predictions)
    critical = metrics["critical_at_argmax"]
    missed = critical["missed_sos"]["failures"]
    false = critical["false_sos"]["failures"]
    medication = critical["medication_response_error"]["rate"] or 0.
    score = (0.25 * metrics["macro_f1"] + 0.40 * metrics["entity_f1"]
             + 0.25 * metrics["joint_exact_accuracy"] + 0.10 * (1 - medication)
             - 0.5 * (8 * missed + false) / len(rows))
    return score, metrics


def train(args: argparse.Namespace) -> None:
    if args.batch_size < 1 or args.cpu_threads < 1:
        raise ValueError("Batch size and CPU thread count must be positive.")
    if args.output.resolve() in {(ROOT / f"model{suffix}").resolve()
                                 for suffix in ("", "_v2", "_v3", "_v4")}:
        raise ValueError("V5 training cannot overwrite a historical checkpoint.")
    if (args.output / "selection_frozen.json").exists():
        raise FileExistsError("A selected v5 checkpoint already exists; use a new output directory.")
    verified = input_integrity(args.data, args.warm_start)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_inputs.json").write_text(json.dumps(verified, indent=2) + "\n")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cpu")
    started = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(args.base, revision=REVISION, use_fast=True)
    rows = {split: read_rows(args.data / f"{split}.jsonl") for split in ("train", "validation")}
    features = {split: encode(tokenizer, value, 128) for split, value in rows.items()}
    ignored = []
    for value in features.values():
        ignored.extend(filter_role_conflicts(value))
        annotate_features(value)
        annotate_verification(value)
    if not any(int(tag) > 0 for feature in features["train"]
               for tag in feature["verification_tags"]):
        raise ValueError("V5 requires positive supervised verification spans.")
    (args.output / "ignored_legacy_role_conflicts.json").write_text(
        json.dumps(ignored, ensure_ascii=False, indent=2) + "\n")
    model = JointMuRILV5(args.base)
    warm_start_v4(model, args.warm_start)
    model.freeze_prefix()
    initial_verification = {key: value.detach().clone()
                            for key, value in model.verification.state_dict().items()}
    cache_prefix(model, features["train"] + features["validation"],
                 tokenizer.pad_token_id, args.batch_size, device)
    config = {
        "version": 5, "model_release": 5, "architecture": "JointMuRILV5",
        "base_model": "google/muril-base-cased", "base_revision": REVISION,
        "tail_layers": 4, "max_length": 128, "intents": list(INTENTS),
        "bio_labels": list(BIO), "verification_labels": list(VERIFICATION_BIO),
        "deploy_default": "tuned.safetensors", "trained_verification_head": True,
        "target_margin": 0.5, "sos_immediate_threshold": 0.85,
        "sos_confirmation_threshold": 0.35, "medication_confidence_threshold": 0.8,
        "safety": {"immediate_threshold": 0.85, "confirm_threshold": 0.35,
                   "medication_token_threshold": 0.8},
        "sos_positive_loss_weight": 8., "warm_start_sha256": sha256(args.warm_start),
        "selection_split": "validation_only", "preview_only": True,
        "confirmation_required": True, "calibration_required": True,
        "seed": args.seed, "batch_size": args.batch_size,
    }
    history = []
    best_score = -math.inf
    counts = Counter(int(tag) for feature in features["train"] for tag in feature["tags"] if tag >= 0)
    tag_weights = torch.tensor([(max(counts.values()) / max(counts[index], 1)) ** 0.15
                                for index in range(len(BIO))])
    for trial in TRIALS:
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        warm_start_v4(model, args.warm_start)
        model.verification.load_state_dict(initial_verification)
        model.freeze_prefix()
        optimizer = torch.optim.AdamW([
            {"params": model.encoder.encoder.layer[model.split_layer:].parameters(), "lr": trial["encoder_lr"]},
            {"params": list(model.intent.parameters()) + list(model.entity.parameters()), "lr": 3e-5},
            {"params": model.target.parameters(), "lr": 5e-5},
            {"params": model.verification.parameters(), "lr": 3e-4},
        ], weight_decay=0.01)
        steps = math.ceil(len(features["train"]) / args.batch_size) * trial["epochs"]
        warmup = max(1, int(0.1 * steps))
        def lr_scale(step):
            if step < warmup:
                return (step + 1) / warmup
            fraction = min(1., (step - warmup) / max(1, steps - warmup))
            return 0.2 + 0.8 * (1 + math.cos(math.pi * fraction)) / 2
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
        for epoch in range(1, trial["epochs"] + 1):
            model.eval()
            model.encoder.encoder.layer[model.split_layer:].train()
            model.dropout.train()
            model.target.train()
            model.verification.train()
            totals = Counter()
            groups = batches(features["train"], args.batch_size, True)
            for batch_index, group in enumerate(groups, 1):
                mask = mask_for(group, device)
                hidden = model.tail(pack(group, "prefix", 0., device), mask)
                intent_logits, emissions = model.heads(hidden, mask)
                intent_loss = safety_weighted_cross_entropy(
                    intent_logits, torch.tensor([feature["intent"] for feature in group]))
                tags = pack(group, "tags", IGNORE, device)
                token_weights = pack(group, "token_weights", 0., device)
                token_losses = F.cross_entropy(emissions.transpose(1, 2), tags,
                                              weight=tag_weights, ignore_index=IGNORE, reduction="none")
                token_loss = (token_losses * token_weights).sum() / token_weights.sum().clamp_min(1)
                role_weights = pack(group, "role_weights", 0., device)
                role_loss = (F.binary_cross_entropy_with_logits(
                    model.target_logits(hidden, mask), pack(group, "roles", 0., device),
                    reduction="none") * role_weights).sum() / role_weights.sum().clamp_min(1)
                auxiliary_loss = verification_loss(model.verification_logits(hidden),
                                                     pack(group, "verification_tags", IGNORE, device))
                loss = intent_loss + trial["token_weight"] * token_loss + 0.6 * role_loss + auxiliary_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.)
                optimizer.step()
                scheduler.step()
                for name, value in (("intent_loss", intent_loss), ("token_loss", token_loss),
                                    ("role_loss", role_loss), ("verification_loss", auxiliary_loss)):
                    totals[name] += float(value.detach()) * len(group)
                if batch_index % 100 == 0:
                    print(json.dumps({"trial": trial["name"], "epoch": epoch,
                                      "batch": batch_index, "total_batches": len(groups)}), flush=True)
            raw = collect_v5_raw(model, features["validation"], args.batch_size,
                                 tokenizer.pad_token_id, device)
            score, metrics = validation_score(rows["validation"], features["validation"], raw, config)
            record = {"trial": trial, "epoch": epoch, "selection_score": score,
                      "intent_macro_f1": metrics["macro_f1"], "entity_f1": metrics["entity_f1"],
                      "joint_exact_accuracy": metrics["joint_exact_accuracy"],
                      "elapsed_seconds": round(time.monotonic() - started, 1),
                      **{name: value / len(features["train"]) for name, value in totals.items()}}
            history.append(record)
            print(json.dumps(record), flush=True)
            write_rows(args.output / "training_history.jsonl", history)
            if score > best_score:
                best_score = score
                save_v5(model, args.output / "tuned.safetensors")
                selected_config = {**config, "selected_trial": trial, "selected_epoch": epoch,
                                   "selection_score": score, "torch_version": str(torch.__version__)}
                (args.output / "config.json").write_text(json.dumps(selected_config, indent=2) + "\n")
                (args.output / "selected_validation.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if input_integrity(args.data, args.warm_start) != verified:
        raise ValueError("Training inputs changed during optimization; selection is not frozen.")
    paths = [args.output / "tuned.safetensors", args.output / "config.json",
             args.data / "train.jsonl", args.data / "validation.jsonl"]
    selection = {
        "selected": json.loads((args.output / "config.json").read_text()),
        "trials": list(TRIALS), "sha256": {str(path.relative_to(ROOT)): sha256(path) for path in paths},
        "pretraining_verified_inputs": verified, "holdout_inference_during_training": False,
        "holdout_integrity_checked": True, "duration_seconds": round(time.monotonic() - started, 1),
        "selection_formula": ".25 intent F1 + .40 entity F1 + .25 joint + .10 medicine accuracy - .5*(8 SOS misses + false positives)/validation rows",
        "calibration_status": "not_yet_fitted; validation-only calibration required before release",
    }
    (args.output / "selection_frozen.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(json.dumps({"phase": "training_complete", "selection": selection}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="google/muril-base-cased")
    parser.add_argument("--data", type=Path, default=ROOT / "data_v5")
    parser.add_argument("--output", type=Path, default=ROOT / "model_v5")
    parser.add_argument("--warm-start", type=Path, default=ROOT / "model_v4/tuned.safetensors")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--cpu-threads", type=int, default=6)
    parser.add_argument("--seed", type=int, default=523)
    train(parser.parse_args())


if __name__ == "__main__":
    main()
