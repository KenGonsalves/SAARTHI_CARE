"""Routing, contextual suppression and medication confirmation contracts."""
import copy

import pytest

from safety_router import SafetyConfig, route_safety


def route(text, probability=.01, intent="OUT_OF_SCOPE", entities=None, spans=None, config=None):
    return route_safety(text, probability, intent, entities or [], spans or [], config)


@pytest.mark.parametrize("probability,expected", [
    (0., "NORMAL_FLOW"), (.349999, "NORMAL_FLOW"), (.35, "CONFIRM_SOS"),
    (.849999, "CONFIRM_SOS"), (.85, "IMMEDIATE_SOS"), (1., "IMMEDIATE_SOS"),
])
def test_exact_probability_boundaries(probability, expected):
    assert route("Please open my appointment list", probability)["safety_route"] == expected


@pytest.mark.parametrize("text", [
    "I cannot breathe; please come now.",
    "I have severe chest pain.",
    "मेरी सांस नहीं आ रही है।",
    "मला श्वास घेता येत नाही.",
    "Meri saans nahi aa rahi hai, help me.",
    "Mala shwas gheta yet nahi, help pahije.",
    "The bleeding won't stop.",
    "My mother cannot breathe, send help.",
    "He is unconscious right now.",
    "I fell and cannot get up.",
    "मी पडलो आहे आणि उठता येत नाही.",
    "Mujhe saans lene mein dikkat ho rahi hai.",
    "My father is not responding.",
    "I am choking on food.",
    "I am not fine now, I cannot breathe.",
    "Theek hai ab, lekin phir se chest pain hai.",
    "I was fine now I have chest pain again.",
    "I cant breath.",
    "I have chestpain.",
    "Mala shvas ghyayla tras hotoy.",
    "मला श्वास घेण्यास त्रास होतोय.",
])
def test_current_emergencies_across_scripts_and_code_mix(text):
    result = route(text)
    assert result["safety_route"] == "IMMEDIATE_SOS"
    assert any(not item["suppressed"] for item in result["red_flags"])
    assert result["requires_user_confirmation"] is True


@pytest.mark.parametrize("text", [
    "I have no chest pain.",
    "I do not have trouble breathing.",
    "Mujhe seene mein dard nahi hai.",
    "मुझे सीने में दर्द नहीं है।",
    "माझ्या छातीत दुखत नाही.",
    "Yesterday I had chest pain, I am fine now.",
    "Kal saans nahi aa rahi thi, theek hai ab.",
    "काल श्वास घेता येत नव्हता, आता बरे आहे.",
    "What should I do if someone cannot breathe?",
    "This is a practice drill: the patient cannot breathe.",
    "Explain what severe bleeding means.",
    'The leaflet says "cannot breathe" as an example.',
])
def test_negated_historical_and_informational_mentions_do_not_override(text):
    result = route(text)
    assert result["safety_route"] == "NORMAL_FLOW"


def test_context_filter_does_not_override_high_model_probability():
    assert route("Yesterday I had chest pain, I am fine now.", .9)["safety_route"] == "IMMEDIATE_SOS"


@pytest.mark.parametrize("text", [
    "I had chest pain yesterday, but now I cannot breathe.",
    "Kal theek tha, ab saans nahi aa rahi hai.",
    "I have no chest pain but I cannot breathe.",
    "Theek hai ab? Nahi, saans nahi aa rahi hai.",
    "कल की बात अलग है। अभी सांस नहीं आ रही है।",
])
def test_current_contrast_is_not_suppressed_by_earlier_context(text):
    assert route(text)["safety_route"] == "IMMEDIATE_SOS"


def test_kal_alone_does_not_mean_resolved_or_historical():
    assert route("Kal ki appointment rehne do, saans nahi aa rahi hai")["safety_route"] == "IMMEDIATE_SOS"


def test_generic_help_pain_emergency_keywords_are_not_red_flags():
    for text in ("Help me find the medicine list", "Where is the emergency button?", "I need मदद with this app", "त्रास settings open करा"):
        assert route(text)["safety_route"] == "NORMAL_FLOW"


def test_scope_does_not_cross_sentences():
    assert route("I had no pain yesterday. My mother cannot breathe now.")["safety_route"] == "IMMEDIATE_SOS"


def test_new_distress_overrides_an_earlier_resolution_in_same_clause():
    assert route("Theek hai ab, phir se saans nahi aa rahi hai")["safety_route"] == "IMMEDIATE_SOS"


@pytest.mark.parametrize("text", ["\"I cannot breathe\" is an example in this leaflet.",
                                  "The practice patient is unconscious."])
def test_quoted_or_practice_reporting_is_suppressed(text):
    assert route(text)["safety_route"] == "NORMAL_FLOW"


def test_invalid_learned_confidence_is_not_silently_ignored_by_router():
    with pytest.raises(ValueError):
        route("Take Medora", spans=[{"text": "Take", "start": 0, "end": 4,
                                    "label": "ACTION", "confidence": float("nan")}])


@pytest.mark.parametrize("text", [
    "This is not a drill, I cannot breathe",
    "I cannot breathe while watching a video",
    "Please explain why I cannot breathe right now",
    "My mother cannot breathe after the practice session",
    "सीने में दर्द नहीं है पर सांस नहीं आ रही",
    "This is not a practice drill: my father is unconscious",
    "There is no simulation; my mother cannot breathe",
    "I cannot breathe after reading an article",
    "The practice is over, I have severe chest pain",
])
def test_incidental_or_negated_information_context_never_hides_current_distress(text):
    assert route(text)["safety_route"] == "IMMEDIATE_SOS"


@pytest.mark.parametrize("text", [
    "The training video explains what severe bleeding means",
    "What is the definition of unconscious?",
    "In this practice drill the patient cannot breathe",
    "यह सिर्फ अभ्यास है: मरीज बेहोश है",
    "सीने में दर्द के बारे में जानकारी चाहिए",
    "Explain the term chest pain for homework",
    "A fictional scene describes severe bleeding",
    "An imaginary story shows a man who cannot breathe",
])
def test_asserted_informational_or_simulated_context_stays_negative(text):
    assert route(text)["safety_route"] == "NORMAL_FLOW"


def test_high_risk_medication_action_preserves_identity():
    text = "Stop Medora and double the dose"
    entities = [{"label": "MEDICINE", "start": 5, "end": 11, "text": "Medora"}]
    original = copy.deepcopy(entities)
    result = route(text, intent="CLARIFY", entities=entities)
    assert entities == original
    assert result["requires_user_confirmation"] is True
    assert "HIGH_RISK_MEDICATION_ACTION" in result["clarification"]["reason_codes"]


def test_low_confidence_and_uncovered_qualifiers_require_confirmation():
    text = "Take Medora 500mg BD"
    spans = [{"text": "Take", "start": 0, "end": 4, "label": "ACTION", "confidence": .79}]
    result = route(text, intent="MEDICATION_LOOKUP", spans=spans)
    reasons = result["clarification"]["reason_codes"]
    assert "LOW_MEDICATION_TOKEN_CONFIDENCE" in reasons
    assert "UNVERIFIED_MEDICATION_QUALIFIER" in reasons


def test_existing_action_confirmation_is_never_relaxed():
    result = route("Medora taken", intent="MEDICATION_TAKEN")
    assert result["requires_user_confirmation"]
    assert "CONFIRM_ACTIVE_DOSE" in result["clarification"]["reason_codes"]


def test_threshold_equality_is_not_low_confidence():
    text = "Medora on alternate days"
    spans = [{"text": "on alternate days", "start": 7, "end": 24, "label": "FREQUENCY", "confidence": .8}]
    result = route(text, intent="MEDICATION_LOOKUP", spans=spans)
    assert not result["requires_user_confirmation"]
    assert result["clarification"] is None


@pytest.mark.parametrize("probability", [float("nan"), float("inf"), -.01, 1.01, True, None])
def test_invalid_probabilities_fail_closed(probability):
    with pytest.raises(ValueError):
        route("text", probability)


@pytest.mark.parametrize("kwargs", [
    {"immediate_threshold": .3, "confirm_threshold": .35},
    {"immediate_threshold": float("nan")},
    {"medication_token_threshold": 1.1},
])
def test_invalid_configuration_rejected(kwargs):
    with pytest.raises(ValueError):
        route("text", config=SafetyConfig(**kwargs))
