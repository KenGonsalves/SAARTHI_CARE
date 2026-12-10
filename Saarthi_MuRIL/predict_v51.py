"""Calibrated MuRIL v5 interpretation with separate, non-executing safety routes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from transformers import AutoTokenizer

from generate_data import BIO, INTENTS, ROOT
from medication_normalizer import normalize_medication_details
from predict import development_next_step
from safety_router import SafetyConfig, route_safety
from train import encode
from v3_decoding import MEDICATION_ACTIONS, clean_span, constrain_entities, select_target
from v5_decoding import decode_spans
from v5_model import VERIFICATION_BIO, JointMuRILV5, collect_v5_raw, restore_v5


def validate_transcripts(transcripts: list[str]) -> list[str]:
    if not isinstance(transcripts, (list, tuple)):
        raise TypeError("Transcripts must be a list of strings.")
    for text in transcripts:
        if not isinstance(text, str):
            raise TypeError("Each transcript must be a string.")
        if not text.strip() or len(text) > 4096:
            raise ValueError("Each transcript must contain 1–4096 characters.")
    return list(transcripts)


def apply_v51_raw(raw: dict, feature: dict, temperatures: dict, config: dict, resolver=None) -> dict:
    """Same calibrated SOS router, with source-preserving medicine resolution."""
    from predict_v5 import apply_v5_raw
    from medicine_resolver import MedicineResolver
    resolver = resolver or MedicineResolver()
    proposal = apply_v5_raw(raw, feature, temperatures, {**config, "target_margin": math.inf})
    def role_score(entity):
        positions = [i for i,(a,b) in enumerate(feature["offsets"])
                     if b>a and a<entity["end"] and b>entity["start"]]
        return float(raw["roles"][positions].mean()) if positions else -100.
    resolved = resolver.resolve(proposal["text"], proposal["intent"], proposal["entities"], role_score)
    proposal["neural_entities_before_resolution"] = proposal["entities"]
    proposal.update(resolved)
    proposal.update(route_safety(proposal["text"], proposal["sos_probability"], proposal["intent"],
                                proposal["entities"], proposal["verification_spans"],
                                SafetyConfig(**config.get("safety", {}))))
    if proposal["requires_medicine_confirmation"]:
        proposal["requires_user_confirmation"] = True
        clarification = proposal.get("clarification") or {"reason_codes":[], "question":"Please confirm the medicine and intended action.", "spans":[]}
        clarification["reason_codes"] = sorted(set(clarification["reason_codes"] + ["MEDICINE_IDENTITY_CONFIRMATION"]))
        clarification["medicine_candidates"] = proposal["medicine_resolution"]
        proposal["clarification"] = clarification
        if proposal["safety_route"] == "NORMAL_FLOW":
            proposal["development_next_step"] = "confirm_medication_interpretation"
    proposal["model_release"] = "5.1"
    return proposal


class SaarthiMuRILV51:
    """Loads an actual v5 overlay and its checkpoint-bound validation calibration."""

    def __init__(self, directory=ROOT / "model_v51", base=None, checkpoint=None, device="cpu"):
        from calibrate_v5 import load_calibration

        directory = Path(directory)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if self.config.get("model_release") != "5.1" or self.config.get("version") != "5.1":
            raise ValueError("Use an actual trained v5 model, not a renamed v4 checkpoint.")
        for key, expected in (("intents", INTENTS), ("bio_labels", BIO),
                              ("verification_labels", VERIFICATION_BIO)):
            if self.config.get(key) != list(expected):
                raise ValueError(f"Checkpoint {key} do not match the application.")
        if self.config.get("trained_verification_head") is not True:
            raise ValueError("The medication verification head has not been trained.")
        weights = directory / (checkpoint or self.config["deploy_default"])
        calibration_path = directory / "calibration.json"
        self.calibration = load_calibration(calibration_path, weights, ROOT / "data_v51/validation.jsonl")
        self.calibration_sha256 = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
        self.device = torch.device(device)
        model_ref = base or self.config["base_model"]
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_ref, revision=self.config["base_revision"], use_fast=True,
        )
        self.model = JointMuRILV5(model_ref, self.config["tail_layers"]).to(self.device)
        restore_v5(self.model, weights)
        self.model.eval()
        from medicine_resolver import MedicineResolver
        lexicon = directory / self.config["lexicon"]
        if hashlib.sha256(lexicon.read_bytes()).hexdigest() != self.config["lexicon_sha256"]:
            raise ValueError("Medicine lexicon differs from selected configuration")
        self.resolver = MedicineResolver(lexicon)

    def predict_many(self, transcripts: list[str]) -> list[dict]:
        transcripts = validate_transcripts(transcripts)
        if not transcripts:
            return []
        for text in transcripts:
            length = len(self.tokenizer(text, truncation=False, add_special_tokens=True)["input_ids"])
            if length > self.config["max_length"]:
                raise ValueError("Transcript exceeds the model token limit; split it into shorter commands.")
        rows = [{"id": str(index), "text": text} for index, text in enumerate(transcripts)]
        features = encode(self.tokenizer, rows, self.config["max_length"], labelled=False)
        raw = collect_v5_raw(self.model, features, 16, self.tokenizer.pad_token_id, self.device)
        outputs = []
        for item, feature in zip(raw, features, strict=True):
            result = apply_v51_raw(item, feature, self.calibration["temperatures"], self.config, self.resolver)
            result["calibration"] = {"applied": True, "artifact_sha256": self.calibration_sha256}
            outputs.append(result)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+")
    parser.add_argument("--model", type=Path, default=ROOT / "model_v51")
    parser.add_argument("--base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    reader = SaarthiMuRILV51(args.model, base=args.base, device=args.device)
    print(json.dumps(reader.predict_many(args.text), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
