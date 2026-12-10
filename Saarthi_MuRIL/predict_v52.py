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
from safety_router import SafetyConfig
from safety_router_v52 import route_safety
from intent_policy_v52 import proposed_intent
from entity_refiner_v52 import refine_entities
from medicine_resolver import MedicineResolver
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


def apply_v52_raw(raw: dict, feature: dict, temperatures: dict, config: dict, resolver=None) -> dict:
    """Keep classifier intent/identity separate from deterministic safety routing.

    No argmax override is hidden in intent metrics. Temperature scaling calibrates
    confidence; the router's CONFIRM_SOS route is not a successful SOS execution.
    """
    for key in ("intent", "token", "verification"):
        value = temperatures.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"A finite positive {key} temperature is required.")
    for key in ("intent_logits", "emissions", "roles", "verification_emissions"):
        if not torch.isfinite(raw[key]).all():
            raise ValueError(f"Non-finite model output: {key}")
    text = feature["row"]["text"]
    probabilities = (raw["intent_logits"] / temperatures["intent"]).softmax(-1)
    chosen = int(probabilities.argmax())
    neural_chosen = chosen
    neural_intent = INTENTS[chosen]
    intent, policy_reason = proposed_intent(text, neural_intent)
    chosen = INTENTS.index(intent)
    emissions = raw["emissions"] / temperatures["token"]
    decoded = decode_spans(text, feature["offsets"], feature["word_ids"],
                           constrain_entities(emissions, intent), labels=BIO,
                           confidence_logits=emissions)
    entities = [cleaned for span in decoded if (cleaned := clean_span(text, span)) is not None]
    scores = []
    for entity in entities:
        if entity["label"] == "MEDICINE":
            positions = [i for i, (a, b) in enumerate(feature["offsets"])
                         if b > a and a < entity["end"] and b > entity["start"]]
            scores.append(float(raw["roles"][positions].mean()))
    resolver = resolver or MedicineResolver()
    def role_score(entity):
        positions = [i for i,(a,b) in enumerate(feature["offsets"]) if b>a and a<entity["end"] and b>entity["start"]]
        return float(raw["roles"][positions].mean()) if positions else -100.
    resolution = resolver.resolve(text, intent, entities, role_score)
    entities = refine_entities(text, intent, resolution["entities"], config.get("recover_temporal", False))
    verification = decode_spans(
        text, feature["offsets"], feature["word_ids"],
        raw["verification_emissions"] / temperatures["verification"],
        labels=VERIFICATION_BIO,
    )
    safety = route_safety(
        text, float(probabilities[INTENTS.index("SOS_REQUEST")]), intent,
        entities, verification, SafetyConfig(**config.get("safety", {})),
    )
    if resolution["requires_medicine_confirmation"]:
        safety["requires_user_confirmation"] = True
        clarification = safety.get("clarification") or {"reason_codes":[], "question":"Confirm the medicine and intended action.","spans":[]}
        clarification["reason_codes"] = sorted(set(clarification["reason_codes"]+["MEDICINE_IDENTITY_CONFIRMATION"]))
        clarification["medicine_candidates"] = resolution["medicine_resolution"]
        safety["clarification"] = clarification
    next_step = development_next_step({"intent": intent, "entities": entities})
    if safety["safety_route"] == "IMMEDIATE_SOS":
        next_step = "show_immediate_sos_and_direct_control"
    elif safety["safety_route"] == "CONFIRM_SOS":
        next_step = "confirm_sos_one_tap"
    elif safety["clarification"] is not None and (
        intent in MEDICATION_ACTIONS or any(reason in {
            "HIGH_RISK_MEDICATION_ACTION", "LOW_MEDICATION_TOKEN_CONFIDENCE",
            "UNVERIFIED_MEDICATION_QUALIFIER",
        } for reason in safety["clarification"]["reason_codes"])
    ):
        next_step = "confirm_medication_interpretation"
    return {
        "text": text, "intent": intent, "intent_score": float(probabilities[chosen]),
        "entities": entities, "status": "interpretation_proposal",
        "development_next_step": next_step, "model_release": "5.2",
        "neural_intent": neural_intent, "neural_intent_score": float(probabilities[neural_chosen]),
        "intent_policy_reason": policy_reason, "intent_is_hybrid_proposal": True,
        "intent_score_source": "calibrated_neural_probability_of_proposed_label",
        "medicine_resolution": resolution["medicine_resolution"],
        "requires_medicine_confirmation": resolution["requires_medicine_confirmation"],
        "rejected_medicine_spans": resolution["rejected_medicine_spans"],
        **safety, "verification_spans": verification,
        "normalized_details": normalize_medication_details(text, verification),
    }


class SaarthiMuRILV52:
    """Loads an actual v5 overlay and its checkpoint-bound validation calibration."""

    def __init__(self, directory=ROOT / "model_v52", base=None, checkpoint=None, device="cpu"):
        from calibrate_v5 import load_calibration

        directory = Path(directory)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if self.config.get("model_release") != "5.2" or self.config.get("version") != "5.2":
            raise ValueError("Use an actual trained v5 model, not a renamed v4 checkpoint.")
        for key, expected in (("intents", INTENTS), ("bio_labels", BIO),
                              ("verification_labels", VERIFICATION_BIO)):
            if self.config.get(key) != list(expected):
                raise ValueError(f"Checkpoint {key} do not match the application.")
        if self.config.get("trained_verification_head") is not True:
            raise ValueError("The medication verification head has not been trained.")
        weights = directory / (checkpoint or self.config["deploy_default"])
        calibration_path = directory / "calibration.json"
        self.calibration = load_calibration(calibration_path, weights, ROOT / "data_v52/validation.jsonl")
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
            result = apply_v52_raw(item, feature, self.calibration["temperatures"], self.config, self.resolver)
            result["calibration"] = {"applied": True, "artifact_sha256": self.calibration_sha256}
            outputs.append(result)
        return outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+")
    parser.add_argument("--model", type=Path, default=ROOT / "model_v52")
    parser.add_argument("--base")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    if args.cpu_threads < 1:
        parser.error("cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    reader = SaarthiMuRILV52(args.model, base=args.base, device=args.device)
    print(json.dumps(reader.predict_many(args.text), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
