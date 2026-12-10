"""Interpret a Whisper transcript as an intent and entity proposal."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from generate_data import BIO, INTENTS, ROOT
from train import JointMuRIL, encode, predict_features, restore_delta

DEFAULT_MODEL = next((ROOT / name for name in ("model_v3", "model_v2", "model")
                      if (ROOT / name / "config.json").is_file()), ROOT / "model_v3")
MEDICINE_RESPONSES = {"MEDICATION_TAKEN", "MEDICATION_SKIP", "MEDICATION_SNOOZE"}
LOOKUPS = {"MEDICATION_LOOKUP", "APPOINTMENT_LOOKUP"}


def development_next_step(proposal):
    """Route a preview without executing anything in the care service."""
    intent = proposal["intent"]
    counts = {}
    for entity in proposal["entities"]:
        label = entity["label"]
        counts[label] = counts.get(label, 0) + 1
    if intent == "OUT_OF_SCOPE":
        return "show_unsupported"
    if intent == "CLARIFY":
        return "ask_clarification"
    if intent in LOOKUPS:
        return "validate_read_with_care_service"
    if intent in MEDICINE_RESPONSES:
        return "confirm_active_dose" if counts.get("MEDICINE") == 1 else "ask_which_dose"
    if intent == "SOS_REQUEST":
        return "show_sos_confirmation_and_direct_control"
    if intent == "LOCATION_SHARE":
        return "confirm_recipient_and_location_consent"
    if intent == "WELLNESS_REPORT":
        return "confirm_wellness_entry" if counts.get("WELLNESS") == 1 else "ask_wellness_detail"
    raise ValueError(f"Unknown intent {intent!r}.")


class SaarthiMuRIL:
    def __init__(self, directory=DEFAULT_MODEL, base=None, checkpoint=None, device="cpu"):
        directory = Path(directory)
        self.config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        if self.config["intents"] != list(INTENTS) or self.config["bio_labels"] != list(BIO):
            raise ValueError("The checkpoint and application use different label orders.")
        model_ref = base or self.config["base_model"]
        self.device = torch.device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_ref, revision=self.config["base_revision"], use_fast=True,
        )
        if self.config.get("version") == 3:
            from v3_model import JointMuRILV3, restore_v3
            self.model = JointMuRILV3(model_ref, self.config["tail_layers"]).to(self.device)
            restore_v3(self.model, directory / (checkpoint or self.config["deploy_default"]))
        else:
            self.model = JointMuRIL(model_ref, self.config["tail_layers"]).to(self.device)
            restore_delta(self.model, directory / (checkpoint or self.config["deploy_default"]))
        self.model.eval()

    def predict_many(self, transcripts):
        rows = [{"id": str(index), "text": text} for index, text in enumerate(transcripts)]
        if any(not row["text"].strip() for row in rows):
            raise ValueError("Each transcript must contain text.")
        if not rows:
            return []
        features = encode(self.tokenizer, rows, self.config["max_length"], labelled=False)
        if self.config.get("version") == 3:
            from v3_model import predict_v3_features
            predictions = predict_v3_features(
                self.model, features, 16, self.tokenizer.pad_token_id, self.device,
                self.config["sos_threshold"], self.config["target_margin"],
            )
        else:
            predictions = predict_features(self.model, features, 16, self.tokenizer.pad_token_id, self.device)
        return [
            {"text": row["text"], "intent": output["intent"], "intent_score": output["intent_score"],
             "entities": output["entities"], "status": "interpretation_proposal",
             "development_next_step": development_next_step(output)}
            for row, output in zip(rows, predictions, strict=True)
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", nargs="+", help="One or more quoted transcripts.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--base", help="Path to a local copy of the pinned Google MuRIL base.")
    parser.add_argument("--checkpoint", choices=("frozen.safetensors", "tuned.safetensors"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    reader = SaarthiMuRIL(args.model, args.base, args.checkpoint, args.device)
    print(json.dumps(reader.predict_many(args.text), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
