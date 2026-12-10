"""Explicit BIO Viterbi paths and conservative calibrated span confidence.

V3 already used legal BIO transitions. This module exposes the constrained path
and confidence for both entity and verification heads without editing v3 code.
"""
from collections.abc import Sequence
import unicodedata

import torch

from generate_data import BIO

IGNORE = -100


def _validate_labels(labels: Sequence[str]) -> None:
    if not labels or labels[0] != "O" or len(set(labels)) != len(labels):
        raise ValueError("BIO labels must be unique and begin with O.")
    for label in labels[1:]:
        if not label.startswith(("B-", "I-")) or len(label) <= 2:
            raise ValueError("Invalid BIO label.")
        if ("B-" + label[2:]) not in labels or ("I-" + label[2:]) not in labels:
            raise ValueError("Each BIO type requires both beginning and inside labels.")


def viterbi_tags(logits: torch.Tensor, offsets: Sequence[tuple[int, int]],
                 word_ids: Sequence[int | None], labels: Sequence[str] = BIO) -> list[int]:
    """Return one tag per original token, using -100 for zero-width specials."""
    _validate_labels(labels)
    if logits.ndim != 2 or logits.shape != (len(offsets), len(labels)) or len(word_ids) != len(offsets):
        raise ValueError("Emission, offset and word-ID dimensions disagree.")
    if not logits.is_floating_point() or torch.isnan(logits).any() or torch.isposinf(logits).any():
        raise ValueError("Emissions must be finite floats or negative infinity, never NaN.")
    positions = []
    last_end = 0
    for index, (start, end) in enumerate(offsets):
        if start < 0 or end < start or (end > start and start < last_end):
            raise ValueError("Token offsets must be nonnegative, ordered and non-overlapping.")
        if end > start:
            positions.append(index)
            last_end = end
    result = [IGNORE] * len(offsets)
    if not positions:
        return result
    # Row-normalization does not affect the maximum path. Raw additive logits
    # avoid NaNs from an impossible row whose every emission is -infinity.
    values = logits[positions]
    size = len(labels)
    standard = logits.new_zeros((size, size))
    continuation = logits.new_full((size, size), -torch.inf)
    continuation[0, 0] = 0.
    inside = []
    for current, label in enumerate(labels):
        if label.startswith("I-"):
            inside.append(current)
            begin = labels.index("B-" + label[2:])
            standard[:, current] = -torch.inf
            standard[[begin, current], current] = 0.
            continuation[[begin, current], current] = 0.
    score = values[0].clone()
    score[inside] = -torch.inf
    origins = []
    for index in range(1, len(positions)):
        previous_word = word_ids[positions[index - 1]]
        same_word = previous_word is not None and previous_word == word_ids[positions[index]]
        transitions = continuation if same_word else standard
        score, origin = (score[:, None] + transitions).max(0)
        score = score + values[index]
        origins.append(origin)
    if not torch.isfinite(score).any():
        raise ValueError("No legal BIO path exists for these emissions.")
    path = [int(score.argmax())]
    for origin in reversed(origins):
        path.append(int(origin[path[-1]]))
    for position, tag in zip(positions, reversed(path), strict=True):
        result[position] = tag
    return result


def decode_spans(text: str, offsets: Sequence[tuple[int, int]],
                 word_ids: Sequence[int | None], logits: torch.Tensor,
                 labels: Sequence[str] = BIO, *,
                 confidence_logits: torch.Tensor | None = None) -> list[dict]:
    """Decode original-source offsets; confidence is minimum selected-token probability.

    Pass unmasked calibrated logits as confidence_logits when logits have an
    intent-specific schema mask. Confidence is not a CRF sequence marginal.
    """
    if any(end > len(text) for _, end in offsets):
        raise ValueError("Token offset exceeds the original text.")
    tags = viterbi_tags(logits, offsets, word_ids, labels)
    confidence_logits = logits if confidence_logits is None else confidence_logits
    if confidence_logits.shape != logits.shape:
        raise ValueError("Confidence emissions have a different shape.")
    if torch.isnan(confidence_logits).any() or torch.isposinf(confidence_logits).any():
        raise ValueError("Confidence emissions contain nonfinite values.")
    probabilities = confidence_logits.softmax(-1)
    spans = []
    for index, tag in enumerate(tags):
        if tag <= 0:
            continue
        confidence = float(probabilities[index, tag])
        if not 0. <= confidence <= 1.:
            raise ValueError("Selected token confidence is not finite.")
        start, end = offsets[index]
        prefix, label = labels[tag].split("-", 1)
        if prefix == "B":
            spans.append({"label": label, "start": start, "end": end,
                          "text": text[start:end], "confidence": confidence})
        else:
            spans[-1]["end"] = end
            spans[-1]["text"] = text[spans[-1]["start"]:end]
            spans[-1]["confidence"] = min(spans[-1]["confidence"], confidence)
    cleaned = []
    for span in spans:
        start, end = span["start"], span["end"]
        def edge(character: str) -> bool:
            return character.isspace() or unicodedata.category(character).startswith("P")
        while start < end and edge(text[start]):
            start += 1
        while end > start and edge(text[end - 1]):
            end -= 1
        if start < end:
            cleaned.append({**span, "start": start, "end": end, "text": text[start:end]})
    return cleaned
