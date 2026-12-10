"""V5 preserves model decisions while exposing separate safety routing."""
import copy

import pytest
import torch

from generate_data import BIO, INTENTS
from predict_v5 import apply_v5_raw, validate_transcripts
from v5_model import VERIFICATION_BIO


def sample(text="No chest pain now", intent="OUT_OF_SCOPE", sos_probability=.5):
    offsets = [(0, 0)]
    cursor = 0
    for word in text.split():
        start = text.index(word, cursor)
        offsets.append((start, start + len(word)))
        cursor = start + len(word)
    offsets.append((0, 0))
    size = len(offsets)
    probabilities = torch.full((len(INTENTS),), 1e-8)
    probabilities[INTENTS.index("SOS_REQUEST")] = sos_probability
    probabilities[INTENTS.index(intent)] = 1 - sos_probability - 8e-8
    feature = {"row": {"id": "test", "text": text}, "offsets": offsets,
               "word_ids": [None, *range(size - 2), None]}
    emissions = torch.full((size, len(BIO)), -12.)
    emissions[:, 0] = 12.
    verification = torch.full((size, len(VERIFICATION_BIO)), -12.)
    verification[:, 0] = 12.
    raw = {"intent_logits": probabilities.log(), "emissions": emissions,
           "roles": torch.zeros(size), "verification_emissions": verification}
    return feature, raw


def test_confirmation_is_not_silently_counted_as_correct_sos_intent():
    feature, raw = sample(sos_probability=.4)
    result = apply_v5_raw(raw, feature, {"intent": 1., "token": 1., "verification": 1.}, {})
    assert result["intent"] == "OUT_OF_SCOPE"
    assert result["safety_route"] == "CONFIRM_SOS"
    assert result["sos_probability"] == pytest.approx(.4)
    assert result["status"] == "interpretation_proposal"
    assert result["requires_user_confirmation"] is True


def test_temperature_uses_actual_sos_logit_not_selected_intent_score():
    feature, raw = sample(sos_probability=.1)
    result = apply_v5_raw(raw, feature, {"intent": 1., "token": 1., "verification": 1.}, {})
    assert result["intent_score"] == pytest.approx(.9)
    assert result["sos_probability"] == pytest.approx(.1)
    assert result["safety_route"] == "NORMAL_FLOW"


def test_router_does_not_mutate_logits_or_invent_medicine_identities():
    feature, raw = sample("stop Novirel 500mg", "CLARIFY", .01)
    raw["emissions"][2, BIO.index("B-MEDICINE")] = 25.
    raw["emissions"][3, BIO.index("I-MEDICINE")] = 25.
    before = copy.deepcopy(raw)
    result = apply_v5_raw(raw, feature, {"intent": 1., "token": 1., "verification": 1.}, {})
    assert result["entities"] == [{"label": "MEDICINE", "start": 5, "end": 18,
                                   "text": "Novirel 500mg"}]
    assert result["requires_user_confirmation"]
    assert all(torch.equal(raw[key], before[key]) for key in raw)
    assert result["normalized_details"][0]["text"] in feature["row"]["text"]


@pytest.mark.parametrize("bad", [[""], ["  "], [None], "not a list", ["a" * 4097]])
def test_input_validation_rejects_empty_nonstring_and_oversized_transcripts(bad):
    with pytest.raises((ValueError, TypeError)):
        validate_transcripts(bad)


def test_empty_batch_supported():
    assert validate_transcripts([]) == []
