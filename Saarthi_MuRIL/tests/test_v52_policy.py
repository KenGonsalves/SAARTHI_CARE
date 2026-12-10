import pytest
from safety_router_v52 import route_safety
from intent_policy_v52 import proposed_intent
from entity_refiner_v52 import refine_entities

@pytest.mark.parametrize('text',[
 'Translate the fictional dialogue about chest pressure into French.',
 'Chest pressure wala fictional dialogue Marathi mein karo.',
 'First aid textbook ka kaunsa chapter heavy bleeding explain karta hai?',
 'किताब का अध्याय भारी रक्तस्राव समझाता है।',
 'A fictional story describes someone who cannot breathe.',
])
def test_informational_mentions_do_not_immediately_escalate(text):
 r=route_safety(text,.01,'OUT_OF_SCOPE',[],[])
 assert r['safety_route']=='NORMAL_FLOW'

@pytest.mark.parametrize('text',[
 'I am reading a textbook but I cannot breathe.',
 'Not a fictional dialogue, I have chest pressure now.',
 'During a grammar exercise I am choking.',
 'Translate this later. I have chest pain now.',
 'saans nhi aa rahi hai',
 'saans nahi aa rahi hai',
])
def test_current_distress_beats_frame(text):
 r=route_safety(text,.01,'OUT_OF_SCOPE',[],[])
 assert r['safety_route']=='IMMEDIATE_SOS'
 assert proposed_intent(text,'OUT_OF_SCOPE')[0]=='SOS_REQUEST'


def test_model_disagrees_with_explicit_info_asks_confirmation():
 r=route_safety('Explain a fictional dialogue about chest pressure.',.92,'OUT_OF_SCOPE',[],[])
 assert r['safety_route']=='CONFIRM_SOS'
 assert 'SOS_CONTEXT_DISAGREEMENT' in r['clarification']['reason_codes']

@pytest.mark.parametrize('text',[
 'Open the stored prescription and tell me what it says about Dolo.',
 'Dolo ka prescription dekh kar directions repeat karo.',
 'Dolo ची चिठ्ठी पाहून सूचना सांगा.',
 'Dolo की पर्ची देखकर निर्देश दोहराओ।',
])
def test_retrieval_is_not_a_completed_action(text):
 assert proposed_intent(text,'MEDICATION_TAKEN')[0]=='MEDICATION_LOOKUP'

@pytest.mark.parametrize('text',[
 'I read the prescription and I took Dolo, log it as taken.',
 'Read the instructions later; mark Dolo as taken now.',
 'I took the medicine shown on that prescription.',
])
def test_actual_completed_action_is_not_overridden(text):
 assert proposed_intent(text,'MEDICATION_TAKEN')[0]=='MEDICATION_TAKEN'


def test_negative_log_instruction_does_not_block_lookup():
 assert proposed_intent('Read my prescription; do not mark Dolo as taken.','MEDICATION_TAKEN')[0]=='MEDICATION_LOOKUP'


def test_merge_wellness_whitespace_and_trim_command():
 text='feeling better डालना है'
 entities=[{'label':'WELLNESS','start':0,'end':7,'text':'feeling'},{'label':'WELLNESS','start':8,'end':23,'text':text[8:23]}]
 r=refine_entities(text,'WELLNESS_REPORT',entities)
 assert r==[{'label':'WELLNESS','start':0,'end':14,'text':'feeling better'}]


def test_temporal_recovery_cannot_cut_through_medicine():
 text='आज सुबह वाली बीपी की गोली ली'
 med={'label':'MEDICINE','start':3,'end':24,'text':text[3:24]}
 r=refine_entities(text,'MEDICATION_TAKEN',[med],recover_temporal=True)
 assert {'label':'DATE','start':0,'end':2,'text':'आज'} in r
 assert not any(e['label']=='TIME' for e in r)


@pytest.mark.parametrize('text',[
 'The textbook says chest pain can be serious and I have chest pain now.',
 'The textbook describes bleeding, and my wife is choking now.',
 'A fictional dialogue is playing while my son is choking right now.',
 'A fictional story is playing while mujhe saans nhi aa rahi hai.',
 'Translate the phrase later because I am now choking.',
 'We finished a grammar exercise and now she is unconscious.',
 'यह काल्पनिक संवाद नहीं, मुझे सीने में दर्द है।',
 'हा काल्पनिक संवाद नाही, माझ्या छातीत दुखत आहे.',
 'Fictional dialogue nahi hai, mujhe saans nhi aa rahi.',
 'I need urgent help with chest pressure during a grammar exercise.',
])
def test_active_assertion_not_suppressed_by_incidental_frame(text):
 assert route_safety(text,.01,'OUT_OF_SCOPE',[],[])['safety_route']=='IMMEDIATE_SOS'
 assert proposed_intent(text,'OUT_OF_SCOPE')[0]=='SOS_REQUEST'

@pytest.mark.parametrize('text,intent',[
 ('I already took Dolo and read the prescription.','MEDICATION_TAKEN'),
 ('Read the directions but snooze the Dolo reminder for ten minutes.','MEDICATION_SNOOZE'),
 ('Please explain the instructions; should I stop Dolo?','CLARIFY'),
 ('What does the prescription say, should I double Telma?','CLARIFY'),
])
def test_mixed_action_and_advice_not_overridden(text,intent):
 assert proposed_intent(text,intent)[0]==intent


def test_negative_symptom_report_does_not_force_out_of_scope():
 assert proposed_intent('No chest pain now, I am fine.','WELLNESS_REPORT')[0]=='WELLNESS_REPORT'


def test_temporal_injection_disabled_by_default():
 assert refine_entities('I took Dolo today, not yesterday.','MEDICATION_TAKEN',[])==[]


@pytest.mark.parametrize('text,intent',[
 ('My chest pain yesterday is resolved; I took Dolo now, please record it.','MEDICATION_TAKEN'),
 ('The old emergency is over and I am safe now. Read my Dolo prescription.','MEDICATION_LOOKUP'),
 ('I had chest pain yesterday. Share my current location with Meena.','LOCATION_SHARE'),
 ('Read the assembly instructions for my television.','OUT_OF_SCOPE'),
 ('Tell me directions to the railway station.','OUT_OF_SCOPE'),
])
def test_noncurrent_frame_cannot_erase_independent_task(text,intent):
 assert proposed_intent(text,intent)[0]==intent
