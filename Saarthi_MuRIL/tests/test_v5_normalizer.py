"""Medication metadata must never rewrite the transcript or medicine identity."""
import copy

import pytest

from medication_normalizer import normalize_medication_details


def span(text, phrase, label, confidence=.93):
    start = text.index(phrase)
    return {"text": phrase, "start": start, "end": start + len(phrase),
            "label": label, "confidence": confidence}


@pytest.mark.parametrize("phrase,normalized", [
    ("500mg", "500 mg"), ("500 mg", "500 mg"), ("5ml", "5 ml"),
    ("५०० मिलीग्राम", "500 mg"), ("half tablet", "0.5 tablet"),
    ("1 goli", "1 tablet"), ("२ गोळ्या", "2 tablet"),
])
def test_quantities_preserve_original_offsets(phrase, normalized):
    text = f"Please record Medora {phrase} after food."
    details = normalize_medication_details(text, [])
    found = next(d for d in details if d["normalized"] == normalized)
    assert text[found["start"]:found["end"]] == found["text"] == phrase
    assert found["confidence"] is None
    assert found["evidence"] == "deterministic"


@pytest.mark.parametrize("phrase,normalized", [
    ("OD", "once_daily"), ("O.D.", "once_daily"), ("BD", "twice_daily"),
    ("TDS", "three_times_daily"), ("subah shaam", "morning_evening"),
    ("सुबह शाम", "morning_evening"), ("सकाळ संध्याकाळ", "morning_evening"),
    ("before food", "before_food"), ("जेवणानंतर", "after_food"),
    ("खाने से पहले", "before_food"),
])
def test_frequency_and_food_qualifiers(phrase, normalized):
    details = normalize_medication_details(f"Medora {phrase}", [])
    assert any(d["label"] == "FREQUENCY" and d["normalized"] == normalized for d in details)


def test_learned_coverage_uses_real_confidence_and_does_not_mutate():
    text = "Stop Medora 500mg BD"
    spans = [span(text, "Stop", "ACTION", .4), span(text, "500mg", "DOSAGE", .91)]
    original = copy.deepcopy(spans)
    details = normalize_medication_details(text, spans)
    assert spans == original
    stop = next(d for d in details if d["normalized"] == "stop")
    assert stop["confidence"] == .4 and stop["evidence"] == "learned+deterministic"
    bd = next(d for d in details if d["normalized"] == "twice_daily")
    assert bd["confidence"] is None


def test_partial_learned_span_does_not_claim_complete_coverage():
    text = "Medora 500 mg"
    details = normalize_medication_details(text, [span(text, "500", "DOSAGE")])
    quantity = next(d for d in details if d["normalized"] == "500 mg")
    assert quantity["confidence"] is None


def test_unrecognized_learned_qualifier_retained_without_invented_normalization():
    text = "Medora on alternate Wednesdays"
    details = normalize_medication_details(text, [span(text, "on alternate Wednesdays", "FREQUENCY")])
    assert details == [{**span(text, "on alternate Wednesdays", "FREQUENCY"),
                        "normalized": None, "evidence": "learned"}]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_confidence_rejected(bad):
    with pytest.raises(ValueError):
        normalize_medication_details("stop", [span("stop", "stop", "ACTION", bad)])


def test_offsets_and_labels_are_validated():
    with pytest.raises(ValueError):
        normalize_medication_details("stop", [{"start": 0, "end": 3, "text": "stop", "label": "ACTION", "confidence": .9}])
    with pytest.raises(ValueError):
        normalize_medication_details("stop", [span("stop", "stop", "MEDICINE")])


def test_unit_substrings_do_not_match_medicine_names():
    assert normalize_medication_details("Goldora tabletops", []) == []


@pytest.mark.parametrize("unit,normalized", [("mg", "mg"), ("ml", "ml"), ("tab", "tablet"), ("goli", "tablet")])
def test_bare_unit_normalization_does_not_invent_a_quantity(unit, normalized):
    details = normalize_medication_details(unit, [])
    assert len(details) == 1
    assert details[0]["normalized"] == normalized
    assert details[0]["confidence"] is None
