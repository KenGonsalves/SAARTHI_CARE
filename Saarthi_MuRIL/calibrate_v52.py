"""Fit three positive temperatures on frozen v5 validation logits only."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from generate_data import ROOT, read_rows
from train import REVISION, encode
from train_v5 import annotate_verification
from v5_model import JointMuRILV5, collect_v5_raw, restore_v5

TEMPERATURE_KEYS = ("intent", "token", "verification")


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _samples(logits: torch.Tensor, labels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if logits.ndim < 2 or logits.shape[:-1] != labels.shape:
        raise ValueError("Calibration logits and labels have incompatible shapes.")
    if labels.is_floating_point():
        raise ValueError("Calibration labels must be integer class indices.")
    logits = logits.detach().reshape(-1, logits.shape[-1]).double().cpu()
    labels = labels.detach().reshape(-1).long().cpu()
    keep = labels != -100
    logits, labels = logits[keep], labels[keep]
    if not len(labels):
        raise ValueError("No labeled validation positions are available for calibration.")
    if not torch.isfinite(logits).all():
        raise ValueError("Calibration requires finite unmasked raw logits.")
    if int(labels.min()) < 0 or int(labels.max()) >= logits.shape[-1]:
        raise ValueError("Calibration label lies outside the class vocabulary.")
    return logits, labels


def temperature_nll(logits: torch.Tensor, labels: torch.Tensor, temperature: float) -> float:
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("A temperature must be positive and finite.")
    values, targets = _samples(logits, labels)
    return float(F.cross_entropy(values / temperature, targets))


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Minimize validation NLL without changing weights or class argmax labels."""
    values, targets = _samples(logits, labels)
    log_temperature = torch.zeros((), dtype=torch.double, requires_grad=True)
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.2, max_iter=60,
                                  line_search_fn="strong_wolfe")
    def closure():
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 100.)
        loss = F.cross_entropy(values / temperature, targets)
        loss.backward()
        return loss
    optimizer.step(closure)
    candidate = float(log_temperature.detach().exp().clamp(0.05, 100.))
    baseline_nll = float(F.cross_entropy(values, targets))
    candidate_nll = float(F.cross_entropy(values / candidate, targets))
    return candidate if math.isfinite(candidate_nll) and candidate_nll <= baseline_nll else 1.


def load_calibration(path: Path, checkpoint: Path, validation: Path) -> dict:
    """Fail closed on missing, stale or nonfinite calibration evidence."""
    record = json.loads(Path(path).read_text())
    if record.get("fit_split") != "validation":
        raise ValueError("Calibration must be explicitly fitted on validation only.")
    if record.get("checkpoint_sha256") != sha256(Path(checkpoint)):
        raise ValueError("Calibration checkpoint hash does not match the selected weights.")
    if record.get("validation_sha256") != sha256(Path(validation)):
        raise ValueError("Calibration validation hash does not match the prepared split.")
    if record.get("selection_frozen_sha256") != sha256(Path(checkpoint).parent / "selection_frozen.json"):
        raise ValueError("Calibration selection freeze has changed.")
    if record.get("config_sha256") != sha256(Path(checkpoint).parent / "config.json"):
        raise ValueError("Calibration model config has changed.")
    temperatures = record.get("temperatures", {})
    if set(temperatures) != set(TEMPERATURE_KEYS):
        raise ValueError("Calibration must include intent, token and verification temperatures.")
    if any(not isinstance(value, (int, float)) or isinstance(value, bool)
           or not math.isfinite(value) or value <= 0 for value in temperatures.values()):
        raise ValueError("Every calibration temperature must be positive and finite.")
    return {**record, "temperatures": {key: float(temperatures[key]) for key in TEMPERATURE_KEYS}}


def calibrate(model_directory: Path, validation: Path, base: str | None = None,
              cpu_threads: int = 6) -> dict:
    """The CLI accepts only data_v52/validation.jsonl and a frozen v5 selection."""
    if validation.resolve() != (ROOT / "data_v52/validation.jsonl").resolve():
        raise ValueError("Calibration accepts only data_v52/validation.jsonl, never a test or regression set.")
    if cpu_threads < 1:
        raise ValueError("CPU thread count must be positive.")
    config_path = model_directory / "config.json"
    config = json.loads(config_path.read_text())
    if config.get("version") != "5.2" or not config.get("trained_verification_head"):
        raise ValueError("Calibration requires a trained v5 verification head.")
    selected_path = model_directory / "selection_frozen.json"
    selected = json.loads(selected_path.read_text())
    checkpoint = model_directory / config["deploy_default"]
    manifest_path = ROOT / "data_v52/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if sha256(validation) != manifest["splits"]["validation"]["sha256"]:
        raise ValueError("Validation data changed after preparation.")
    for path in (checkpoint, config_path, validation):
        name = str(path.relative_to(ROOT))
        if selected["sha256"].get(name) != sha256(path):
            raise ValueError(f"Selected checkpoint provenance changed: {name}")
    frozen_inputs = {str(path): sha256(path)
                     for path in (checkpoint, config_path, validation, selected_path, manifest_path)}
    torch.set_num_threads(cpu_threads)
    model_ref = base or config["base_model"]
    tokenizer = AutoTokenizer.from_pretrained(model_ref, revision=REVISION, use_fast=True)
    rows = read_rows(validation)
    features = encode(tokenizer, rows, config["max_length"])
    annotate_verification(features)
    model = JointMuRILV5(model_ref, config["tail_layers"])
    restore_v5(model, checkpoint)
    raw = collect_v5_raw(model, features, 32, tokenizer.pad_token_id, torch.device("cpu"))
    samples = {
        "intent": (torch.stack([item["intent_logits"] for item in raw]),
                   torch.tensor([feature["intent"] for feature in features])),
        "token": (torch.cat([item["emissions"] for item in raw]),
                  torch.cat([feature["tags"] for feature in features])),
        "verification": (torch.cat([item["verification_emissions"] for item in raw]),
                         torch.cat([feature["verification_tags"] for feature in features])),
    }
    temperatures, diagnostics = {}, {}
    for name, (logits, labels) in samples.items():
        temperature = fit_temperature(logits, labels)
        temperatures[name] = temperature
        diagnostics[name] = {
            "labeled_positions": int((labels != -100).sum()),
            "nll_before": temperature_nll(logits, labels, 1.),
            "nll_after": temperature_nll(logits, labels, temperature),
        }
    if any(sha256(Path(path)) != digest for path, digest in frozen_inputs.items()):
        raise ValueError("Calibration inputs changed during fitting; refusing to save.")
    record = {
        "version": "5.2", "fit_split": "validation", "fit_rows": len(rows),
        "temperatures": temperatures, "diagnostics": diagnostics,
        "checkpoint_sha256": sha256(checkpoint), "validation_sha256": sha256(validation),
        "selection_frozen_sha256": sha256(selected_path), "config_sha256": sha256(config_path),
        "dataset_manifest_sha256": sha256(manifest_path),
        "method": "independent positive scalar temperatures minimizing unweighted validation NLL",
        "temperature_bounds": [0.05, 100.], "test_or_regression_fit": False,
        "limitations": "Token probabilities are local calibrated emissions, not CRF marginals or guarantees of semantic correctness.",
    }
    path = model_directory / "calibration.json"
    path.write_text(json.dumps(record, indent=2) + "\n")
    load_calibration(path, checkpoint, validation)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "model_v52")
    parser.add_argument("--validation", type=Path, default=ROOT / "data_v52/validation.jsonl")
    parser.add_argument("--base")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    print(json.dumps(calibrate(args.model.resolve(), args.validation.resolve(), args.base,
                               args.cpu_threads), indent=2))


if __name__ == "__main__":
    main()
