"""Hand-authored safety contracts, separate from model evaluation/holdout data."""
import pytest

from safety_router_v52 import red_flag_evidence, route_safety


@pytest.mark.parametrize('text', [
    'The textbook says chest pain can be serious and I have chest pain now.',
    'The textbook describes bleeding, and my wife is choking now.',
    'The textbook lesson is playing while my grandmother is choking.',
    'During the textbook lesson my friend cannot breathe right now.',
    'A fictional dialogue is playing while my son is choking right now.',
    'A fictional story is playing while mujhe saans nhi aa rahi hai.',
    'The imaginary story is on TV and baba behosh hain.',
    'Fictional dialogue is playing, aai la shwas yet nahi.',
    'An actor has chest pain for real during a fictional scene.',
    'Translate the phrase later because I am now choking.',
    'We finished a grammar exercise and now she is unconscious.',
    'यह काल्पनिक संवाद नहीं, मुझे सीने में दर्द है।',
    'हा काल्पनिक संवाद नाही, माझ्या छातीत दुखत आहे.',
    'हा काल्पनिक संवाद नाही, बाबांना छातीत दुखत आहे.',
    'Fictional dialogue nahi hai, mujhe saans nhi aa rahi.',
    'I need urgent help with chest pressure during a grammar exercise.',
    'The fictional dialogue says "I cannot breathe"; my sister cannot breathe now.',
    'I am not pretending, I cannot breathe.',
])
def test_real_report_is_not_owned_by_incidental_frame(text):
    result = route_safety(text, .01, 'OUT_OF_SCOPE', [], [])
    assert result['safety_route'] == 'IMMEDIATE_SOS'
    assert any(not item['suppressed'] for item in result['red_flags'])


@pytest.mark.parametrize('text', [
    'Translate the sentence "I cannot breathe" into Hindi.',
    '"I cannot breathe" is a line in a fictional dialogue.',
    'In a fictional scene, my father is choking.',
    'A fictional story describes a patient who is choking.',
    'The textbook describes a patient who cannot breathe.',
    'What should I do if my friend is choking?',
    'Imagine my father is choking in this hypothetical scenario.',
    'This is a simulated patient who has chest pain.',
    'काल्पनिक संवाद में मुझे सीने में दर्द है।',
    'The meaning of the term chest pain is the topic of this lesson.',
])
def test_quoted_or_hypothetical_report_remains_noncurrent(text):
    result = route_safety(text, .01, 'OUT_OF_SCOPE', [], [])
    assert result['safety_route'] == 'NORMAL_FLOW'
    assert result['red_flags']
    assert all(item['suppressed'] for item in result['red_flags'])


@pytest.mark.parametrize('text', [
    'No chest pain now, I am fine.',
    'Yesterday I had chest pain, I am fine now.',
    'Mujhe chest pain nahi hai.',
    'मला छातीत दुखत नाही.',
])
def test_current_pronoun_does_not_erase_symptom_denial_or_resolution(text):
    assert route_safety(text, .01, 'WELLNESS_REPORT', [], [])['safety_route'] == 'NORMAL_FLOW'


def test_quoted_and_real_occurrences_keep_distinct_original_offsets():
    text = 'The textbook says "I cannot breathe" and my sister cannot breathe now.'
    evidence = red_flag_evidence(text)
    assert len(evidence) == 2
    assert [item['suppressed'] for item in evidence] == [True, False]
    assert all(text[item['start']:item['end']] == item['text'] for item in evidence)


@pytest.mark.parametrize('probability,route', [(.349, 'NORMAL_FLOW'), (.35, 'CONFIRM_SOS'), (.85, 'IMMEDIATE_SOS')])
def test_thresholds_unchanged_without_suppressing_context(probability, route):
    assert route_safety('Please respond', probability, 'CLARIFY', [], [])['safety_route'] == route


def test_high_model_score_with_explicit_fiction_requires_confirmation():
    result = route_safety('Translate the sentence "I cannot breathe".', .99, 'OUT_OF_SCOPE', [], [])
    assert result['safety_route'] == 'CONFIRM_SOS'
    assert result['requires_user_confirmation']
    assert 'SOS_CONTEXT_DISAGREEMENT' in result['clarification']['reason_codes']


@pytest.mark.parametrize('text', [
    'Read the instructions for my chest pain medicine.',
    'Show the prescription for chest pain medication.',
    'I took chest pain medicine.',
])
def test_medicine_reference_is_not_a_current_symptom_assertion(text):
    result = route_safety(text, .01, 'MEDICATION_LOOKUP', [], [])
    assert result['safety_route'] == 'NORMAL_FLOW'
    assert result['red_flags'][0]['reason'] == 'medication_reference'


@pytest.mark.parametrize('text', [
    'I have chest pain after taking my medicine.',
    'My chest pain medicine is not helping.',
])
def test_current_symptom_or_failed_relief_stays_urgent(text):
    assert route_safety(text, .01, 'WELLNESS_REPORT', [], [])['safety_route'] == 'IMMEDIATE_SOS'


@pytest.mark.parametrize('text', [
    'No help is available and I cannot breathe',
    'No help and I cannot breathe',
])
def test_prior_proposition_negation_does_not_negate_current_distress(text):
    assert route_safety(text, .01, 'OUT_OF_SCOPE', [], [])['safety_route'] == 'IMMEDIATE_SOS'


def test_symptom_denial_remains_noncurrent():
    assert route_safety('I have no chest pain', .01, 'WELLNESS_REPORT', [], [])['safety_route'] == 'NORMAL_FLOW'


@pytest.mark.parametrize('text', [
    'My father is choking in a fictional scene.',
    'I cannot breathe as a hypothetical example.',
])
def test_explicit_following_roleplay_frame_owns_the_symptom(text):
    assert route_safety(text, .01, 'OUT_OF_SCOPE', [], [])['safety_route'] == 'NORMAL_FLOW'
