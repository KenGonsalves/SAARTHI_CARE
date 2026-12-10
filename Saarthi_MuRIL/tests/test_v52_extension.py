import pytest
from safety_router_v52_extension import extension_evidence, apply_extension


@pytest.mark.parametrize('text',[
 'Mala emergency response hava.',
 'mujhe turant madad chahiye',
 'Mi padli ani ubha rahu shakat nahi.',
 'Koni tatdine madatila ya.',
 'No transport is available and mala urgent help havi.',
 'I require immediate assistance.',
 'Mi padlo ani uthu shakat nhi.',
 'Padlo ani ubha rahu shakat nahi; koni tatdine madatila ya.',
 'Mala real emergency response hava: ya kshani jaminivarun sharir uchalta na yenyachi avastha hotay.',
])
def test_explicit_urgent_distress_has_active_evidence(text):
 assert any(not e['suppressed'] for e in extension_evidence(text))


@pytest.mark.parametrize('text',[
 'If I need urgent help, how do I use the app?',
 'Agar mujhe turant madad chahiye, kya karna hota hai?',
 'Mala emergency response hava nahi.',
 'I do not require immediate assistance.',
 'Yesterday I needed a rest; padlo ani ubha rahu shakat nahi hota.',
 'Kal mi padlo ani ubha rahu shakat nahi hota, ab theek hai.',
 'Translate the fictional sentence "mala emergency response hava".',
 'This is a drill: "koni tatdine madatila ya".',
 'Imagine I require immediate assistance.',
 'Mala medicine app madhye help havi.',
 'I need urgent help with my app login.',
])
def test_negated_historical_hypothetical_and_routine_are_not_active(text):
 assert not any(not e['suppressed'] for e in extension_evidence(text))


def test_correction_keeps_raw_evidence_and_input_immutable():
 before={'text':'Mala emergency response hava.','intent':'CLARIFY','intent_score':.6,
         'neural_intent':'CLARIFY','neural_intent_score':.6,'sos_probability':.2,
         'entities':[],'red_flags':[],'clarification':None,'safety_route':'NORMAL_FLOW',
         'status':'interpretation_proposal'}
 after=apply_extension(before)
 assert before['intent']=='CLARIFY' and before['red_flags']==[]
 assert after['intent']=='SOS_REQUEST' and after['intent_score']==.2
 assert after['neural_intent']=='CLARIFY' and after['neural_intent_score']==.6
 assert after['safety_route']=='IMMEDIATE_SOS' and after['requires_user_confirmation']
 assert after['status']=='interpretation_proposal'


@pytest.mark.parametrize('text', [
 'The textbook says to ask for help and now mala emergency response hava.',
 'Yesterday the app failed and now mala emergency response hava.',
 'Kal mala emergency response hava hota, now mala emergency response hava.',
 'My mother just said "mala emergency response hava".',
])
def test_new_current_request_has_its_own_scope(text):
 assert any(not e['suppressed'] for e in extension_evidence(text))


@pytest.mark.parametrize('text', [
 'If she falls and mala emergency response hava, what should I do?',
 "Translate 'mala emergency response hava' into English.",
 'Mala emergency response hava, as a fictional example.',
 'The fictional dialogue says mala emergency response hava.',
 'I need urgent help with my medicine reminder.',
 'I need urgent help to reset my password.',
 'For my appointment booking, I need urgent help.',
 'I need urgent help with my homework.',
])
def test_quoted_conditional_and_routine_scopes_do_not_create_an_emergency(text):
 assert not any(not e['suppressed'] for e in extension_evidence(text))


def test_suppressed_routine_request_cannot_demote_current_medical_distress():
 before={'text':'I need urgent help with my medicine reminder because I cannot breathe.',
         'intent':'SOS_REQUEST','intent_score':.2,'neural_intent':'OUT_OF_SCOPE',
         'neural_intent_score':.8,'sos_probability':.2,'entities':[],
         'red_flags':[{'category':'breathing','suppressed':False}],
         'clarification':None,'safety_route':'IMMEDIATE_SOS','status':'interpretation_proposal'}
 after=apply_extension(before)
 assert after['intent']=='SOS_REQUEST'
 assert after['safety_route']=='IMMEDIATE_SOS'


def test_override_retains_complete_prior_proposal_with_medicine_identity():
 before={'text':'Mala emergency response hava. I took Dolo.',
         'intent':'MEDICATION_TAKEN','intent_score':.7,
         'neural_intent':'MEDICATION_TAKEN','neural_intent_score':.7,
         'sos_probability':.2,'entities':[{'label':'MEDICINE','text':'Dolo','start':36,'end':40}],
         'medicine_resolution':[{'original':'Dolo','canonical':'Dolo'}],
         'red_flags':[],'clarification':None,'safety_route':'NORMAL_FLOW',
         'status':'interpretation_proposal'}
 after=apply_extension(before)
 assert after['pre_safety_proposal']==before
 assert after['pre_safety_proposal'] is not before
 assert after['pre_safety_proposal']['entities'] is not before['entities']
 assert after['entities']==[] and after['intent']=='SOS_REQUEST'
 assert after['intent_score_source']=='calibrated_neural_probability_of_proposed_label'


def test_completed_routine_task_does_not_suppress_a_new_urgent_request():
 text='I asked for my login yesterday, and now mala emergency response hava.'
 assert any(not e['suppressed'] for e in extension_evidence(text))


def test_quoted_and_current_requests_keep_original_offsets():
 text="Translate 'mala emergency response hava' later and now mala emergency response hava."
 evidence=extension_evidence(text)
 assert [e['suppressed'] for e in evidence]==[True,False]
 assert all(text[e['start']:e['end']]==e['text'] for e in evidence)


def test_release_loader_verifies_frozen_evidence_before_loading(monkeypatch):
 from predict_v52_release import SaarthiMuRILV52Release, SaarthiMuRILV52, ROOT
 import v52_release_evidence
 calls=[]
 def verify():
  calls.append('verified')
  return {'snapshot':{'parent_selected_model_evidence':{'model':'model_v52'}}}
 def parent_init(self,**kwargs):
  assert calls==['verified']
  calls.append(kwargs)
 monkeypatch.setattr(v52_release_evidence,'verify_candidate_b',verify)
 monkeypatch.setattr(SaarthiMuRILV52,'__init__',parent_init)
 SaarthiMuRILV52Release()
 assert calls[1]['directory']==ROOT/'model_v52'


@pytest.mark.parametrize('kwargs',[
 {'directory':'model_v51'}, {'base':'some-other-backbone'}, {'checkpoint':'other.safetensors'},
])
def test_release_loader_rejects_unbound_model_inputs(monkeypatch,kwargs):
 from predict_v52_release import SaarthiMuRILV52Release, SaarthiMuRILV52
 import v52_release_evidence
 monkeypatch.setattr(v52_release_evidence,'verify_candidate_b',lambda:{'snapshot':{'parent_selected_model_evidence':{'model':'model_v52'}}})
 def forbidden(*args,**kwargs):
  raise AssertionError('Model must not load before binding validation')
 monkeypatch.setattr(SaarthiMuRILV52,'__init__',forbidden)
 with pytest.raises(ValueError,match='frozen selected model'):
  SaarthiMuRILV52Release(**kwargs)
