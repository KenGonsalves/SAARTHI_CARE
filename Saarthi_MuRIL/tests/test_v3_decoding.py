"""Behavior tests for proposal-only decoding; no benchmark examples."""
import pytest
import torch

from generate_data import BIO, INTENTS
from v3_decoding import choose_intent, clean_span, constrain_entities, select_target


def test_sos_threshold_returns_selected_probability():
    scores = torch.zeros(len(INTENTS))
    scores[INTENTS.index("WELLNESS_REPORT")] = 0.65
    scores[INTENTS.index("SOS_REQUEST")] = 0.35
    intent, score = choose_intent(scores, 0.3)
    assert intent == "SOS_REQUEST"
    assert score == pytest.approx(0.35)


def test_sos_below_threshold_does_not_override():
    scores = torch.zeros(len(INTENTS))
    scores[INTENTS.index("OUT_OF_SCOPE")] = 0.9
    scores[INTENTS.index("SOS_REQUEST")] = 0.1
    assert choose_intent(scores, 0.25)[0] == "OUT_OF_SCOPE"


@pytest.mark.parametrize("text,expected", [
    (" Dolo 650 mg tablet, ", "Dolo 650 mg tablet"),
    ("पित्ताची गोळी।", "पित्ताची गोळी"),
    ("Q-10 0.5 mg", "Q-10 0.5 mg"),
    ("ten minutes?", "ten minutes"),
])
def test_span_edges_trim_punctuation_but_preserve_interior(text, expected):
    span = clean_span(text, {"label": "MEDICINE", "start": 0, "end": len(text), "text": text})
    assert span["text"] == expected
    assert text[span["start"]:span["end"]] == expected


def test_empty_span_is_dropped():
    assert clean_span(" , ", {"label": "TIME", "start": 0, "end": 3}) is None


def test_non_actionable_intent_has_no_action_slots():
    logits = torch.zeros(5, len(BIO))
    constrained = constrain_entities(logits, "OUT_OF_SCOPE")
    assert torch.isfinite(constrained[:, 0]).all()
    assert torch.isneginf(constrained[:, 1:]).all()


def test_appointment_does_not_emit_medicines():
    logits = constrain_entities(torch.zeros(5, len(BIO)), "APPOINTMENT_LOOKUP")
    assert torch.isneginf(logits[:, BIO.index("B-MEDICINE")]).all()
    assert torch.isfinite(logits[:, BIO.index("B-DATE")]).all()


def test_clear_target_is_selected_and_non_medicine_retained():
    entities = [
        {"label": "MEDICINE", "start": 0, "end": 2, "text": "aa"},
        {"label": "MEDICINE", "start": 3, "end": 5, "text": "bb"},
        {"label": "TIME", "start": 6, "end": 8, "text": "cc"},
    ]
    result = select_target(entities, [-2.0, 3.0], margin=1.0)
    assert result == entities[1:]


def test_ambiguous_targets_remain_for_clarification():
    entities = [{"label": "MEDICINE", "text": "aa"}, {"label": "MEDICINE", "text": "bb"}]
    assert select_target(entities, [0.1, 0.2], margin=1.0) == entities


def test_single_medicine_is_never_fabricated_or_replaced():
    entities = [{"label": "MEDICINE", "text": "aa"}]
    assert select_target(entities, [-5.0], margin=1.0) == entities
    assert select_target([], [], margin=1.0) == []


@pytest.mark.parametrize('scores', [[0., 0.], [float('nan'), 2.], [float('inf'), 2.]])
def test_ties_and_nonfinite_targets_preserve_ambiguity_even_at_zero_margin(scores):
    entities = [{"label": "MEDICINE", "text": "aa"}, {"label": "MEDICINE", "text": "bb"}]
    assert select_target(entities, scores, margin=0.) == entities


def test_invalid_threshold_rejected():
    with pytest.raises(ValueError):
        choose_intent(torch.zeros(len(INTENTS)), 0.)


def test_invalid_offsets_rejected():
    with pytest.raises(ValueError):
        clean_span('abc', {'start': 0, 'end': 4})


def test_candidate_score_count_checked():
    with pytest.raises(ValueError):
        select_target([{'label': 'MEDICINE'}], [], 1.)
