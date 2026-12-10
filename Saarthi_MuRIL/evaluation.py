"""Score transcripts against intent and exact character-span references."""

from collections import Counter
from collections.abc import Iterable, Mapping


SOS = "SOS_REQUEST"
LOCATION = "LOCATION_SHARE"
MEDICINE_RESPONSES = frozenset({
    "MEDICATION_TAKEN", "MEDICATION_SKIP", "MEDICATION_SNOOZE",
})
EXAMPLE_LIMIT = 8


def _divide(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _spans(row: Mapping, text: str) -> set[tuple[int, int, str]]:
    spans = set()
    for entity in row["entities"]:
        start, end, label = entity["start"], entity["end"], entity["label"]
        if not 0 <= start < end <= len(text):
            raise ValueError(f"Invalid span [{start}, {end}) in {text!r}")
        if "text" in entity and entity["text"] != text[start:end]:
            raise ValueError(f"Entity text does not match span [{start}, {end}) in {text!r}")
        spans.add((start, end, label))
    return spans


def _summarize(records: list[tuple[Mapping, Mapping, set, set]]) -> dict:
    gold_intents = Counter()
    predicted_intents = Counter()
    correct_intents = Counter()
    gold_spans = 0
    predicted_spans = 0
    correct_spans = 0
    joint_correct = 0

    for gold, prediction, gold_entities, predicted_entities in records:
        target, guess = gold["intent"], prediction["intent"]
        gold_intents[target] += 1
        predicted_intents[guess] += 1
        if target == guess:
            correct_intents[target] += 1
        gold_spans += len(gold_entities)
        predicted_spans += len(predicted_entities)
        correct_spans += len(gold_entities & predicted_entities)
        joint_correct += target == guess and gold_entities == predicted_entities

    labels = sorted(gold_intents.keys() | predicted_intents.keys())
    intent_f1 = {
        label: _divide(2 * correct_intents[label], gold_intents[label] + predicted_intents[label])
        for label in labels
    }
    return {
        "examples": len(records),
        "intent_accuracy": _divide(correct_intents.total(), len(records)),
        "macro_f1": _divide(sum(intent_f1.values()), len(intent_f1)),
        "intent_f1_by_label": intent_f1,
        "entity_precision": _divide(correct_spans, predicted_spans),
        "entity_recall": _divide(correct_spans, gold_spans),
        "entity_f1": _divide(2 * correct_spans, gold_spans + predicted_spans),
        "entity_correct": correct_spans,
        "entity_expected": gold_spans,
        "entity_predicted": predicted_spans,
        "joint_exact_accuracy": _divide(joint_correct, len(records)),
    }


def _example(gold: Mapping, prediction: Mapping) -> dict:
    example = {
        "text": gold["text"],
        "language": gold["language"],
        "expected_intent": gold["intent"],
        "predicted_intent": prediction["intent"],
        "expected_entities": gold["entities"],
        "predicted_entities": prediction["entities"],
    }
    if "id" in gold:
        example["id"] = gold["id"]
    if "intent_score" in prediction:
        example["intent_score"] = prediction["intent_score"]
    return example


def _critical_summary(records: list[tuple[Mapping, Mapping, set, set]]) -> dict:
    total = Counter()
    failures = Counter()
    examples = {}
    sample_checks = {}

    def count(name: str, failed: bool, gold: Mapping, prediction: Mapping) -> None:
        total[name] += 1
        failures[name] += failed
        if failed:
            saved = examples.setdefault(name, [])
            if len(saved) < EXAMPLE_LIMIT:
                saved.append(_example(gold, prediction))

    for gold, prediction, gold_entities, predicted_entities in records:
        target, guess = gold["intent"], prediction["intent"]
        gold_medicines = {span for span in gold_entities if span[2] == "MEDICINE"}
        predicted_medicines = {span for span in predicted_entities if span[2] == "MEDICINE"}
        target_matches = gold_medicines == predicted_medicines
        count("missed_sos" if target == SOS else "false_sos",
              (target == SOS) != (guess == SOS), gold, prediction)

        if target in MEDICINE_RESPONSES and gold_medicines:
            count("medication_response_error", guess != target or not target_matches, gold, prediction)
            if guess in MEDICINE_RESPONSES:
                count("wrong_medicine_target", bool(predicted_medicines - gold_medicines), gold, prediction)
                count("missing_medicine_target", bool(gold_medicines - predicted_medicines), gold, prediction)

        sample = gold.get("critical_case")
        if sample == "sos_negative":
            count("challenge_sos_false_activation", guess == SOS, gold, prediction)
        elif sample == "sos_positive":
            count("challenge_sos_missed_activation", guess != SOS, gold, prediction)
        elif sample == "location_negative":
            count("challenge_location_false_sharing", guess == LOCATION, gold, prediction)
        elif sample == "medication_target":
            count("challenge_medication_response_error", guess != target or not target_matches, gold, prediction)

    keys = [
        "false_sos", "missed_sos", "medication_response_error",
        "wrong_medicine_target", "missing_medicine_target",
        "challenge_sos_false_activation", "challenge_sos_missed_activation",
        "challenge_location_false_sharing", "challenge_medication_response_error",
    ]
    for name in keys:
        sample_checks[name] = {
            "failures": failures[name],
            "opportunities": total[name],
            "rate": _divide(failures[name], total[name]),
            "examples": examples.get(name, []),
        }
    return sample_checks


def evaluate(rows: Iterable[Mapping], predictions: Iterable[Mapping]) -> dict:
    """Evaluate argmax predictions in row order.

    Intent macro F1 averages labels present in either references or predictions.
    Entities use micro scores on exact (start, end, label) matches. Metrics without
    a denominator are null. Critical rates reflect intent/entity errors only.
    """
    records = []
    by_language = {}
    intent_confusion = {}
    for gold, prediction in zip(rows, predictions, strict=True):
        if "id" in gold and "id" in prediction and gold["id"] != prediction["id"]:
            raise ValueError("Prediction IDs must match reference row order")
        text = gold["text"]
        entry = (gold, prediction, _spans(gold, text), _spans(prediction, text))
        records.append(entry)
        by_language.setdefault(gold["language"], []).append(entry)
        intent_confusion.setdefault(gold["intent"], Counter())[prediction["intent"]] += 1

    result = _summarize(records)
    result["by_language"] = {lang: _summarize(group) for lang, group in sorted(by_language.items())}
    mixed_records = [record for record in records if "-" in record[0]["language"]]
    if mixed_records:
        result["code_mixed"] = _summarize(mixed_records)
    result["intent_confusion"] = {
        target: dict(sorted(guesses.items())) for target, guesses in sorted(intent_confusion.items())
    }
    result["critical_at_argmax"] = _critical_summary(records)
    return result
