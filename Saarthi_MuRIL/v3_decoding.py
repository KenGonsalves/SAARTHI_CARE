"""Intent-aware, character-exact decoding for non-executing proposals."""
import math
import unicodedata

import torch

from generate_data import BIO, INTENTS

ALLOWED = {
    "MEDICATION_TAKEN": {"MEDICINE", "DATE", "TIME"},
    "MEDICATION_SKIP": {"MEDICINE", "DATE", "TIME"},
    "MEDICATION_SNOOZE": {"MEDICINE", "DATE", "TIME", "DURATION"},
    "MEDICATION_LOOKUP": {"MEDICINE", "DATE", "TIME"},
    "APPOINTMENT_LOOKUP": {"DATE", "TIME"},
    "WELLNESS_REPORT": {"WELLNESS", "DATE", "TIME"},
    "LOCATION_SHARE": {"LOCATION", "CAREGIVER"},
    "SOS_REQUEST": {"LOCATION", "CAREGIVER"},
    "CLARIFY": {"MEDICINE", "DATE", "TIME", "CAREGIVER"},
    "OUT_OF_SCOPE": set(),
}
MEDICATION_ACTIONS = {"MEDICATION_TAKEN", "MEDICATION_SKIP", "MEDICATION_SNOOZE"}


def choose_intent(probabilities: torch.Tensor, sos_threshold: float) -> tuple[str, float]:
    """Use a lower validation-selected SOS threshold; never suppress argmax SOS."""
    if not 0 < sos_threshold <= 1:
        raise ValueError("SOS threshold must be in (0, 1].")
    selected = int(probabilities.argmax())
    sos_index = INTENTS.index("SOS_REQUEST")
    if float(probabilities[sos_index]) >= sos_threshold:
        selected = sos_index
    return INTENTS[selected], float(probabilities[selected])


def constrain_entities(logits: torch.Tensor, intent: str) -> torch.Tensor:
    """Apply a documented slot schema, without injecting spans or lexicons."""
    constrained = logits.clone()
    forbidden = [index for index, tag in enumerate(BIO) if index and tag[2:] not in ALLOWED[intent]]
    constrained[:, forbidden] = -torch.inf
    return constrained


def clean_span(text: str, entity: dict) -> dict | None:
    """Trim edge punctuation/whitespace using original Unicode character offsets."""
    start, end = entity["start"], entity["end"]
    if not 0 <= start <= end <= len(text):
        raise ValueError("Span lies outside the source text.")
    def edge(character: str) -> bool:
        return character.isspace() or unicodedata.category(character).startswith("P")
    while start < end and edge(text[start]):
        start += 1
    while end > start and edge(text[end - 1]):
        end -= 1
    if start == end:
        return None
    return {"label": entity["label"], "start": start, "end": end, "text": text[start:end]}


def select_target(entities: list[dict], medicine_scores: list[float], margin: float) -> list[dict]:
    """Resolve only a clear learned preference; preserve ambiguity for confirmation."""
    medicines = [index for index, entity in enumerate(entities) if entity["label"] == "MEDICINE"]
    if len(medicines) != len(medicine_scores):
        raise ValueError("Each medicine candidate needs a target score.")
    if len(medicines) < 2 or math.isinf(margin):
        return entities
    if not all(math.isfinite(score) for score in medicine_scores):
        return entities
    ranked = sorted(range(len(medicines)), key=lambda index: medicine_scores[index], reverse=True)
    gap = medicine_scores[ranked[0]] - medicine_scores[ranked[1]]
    if gap <= 0 or gap < margin:
        return entities
    chosen = medicines[ranked[0]]
    return [entity for index, entity in enumerate(entities) if index not in medicines or index == chosen]
