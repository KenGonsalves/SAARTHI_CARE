import pytest
import torch
from test_v5_inference import sample
from predict_v52 import apply_v52_raw
from evaluate_v52 import metric_failures, score_v5
from test_v5_evaluation import gold, pred


def test_rule_corrected_intent_retains_neural_evidence():
 f,r=sample('saans nhi aa rahi hai','OUT_OF_SCOPE',.01)
 p=apply_v52_raw(r,f,{'intent':1.,'token':1.,'verification':1.},{})
 assert p['intent']=='SOS_REQUEST' and p['neural_intent']=='OUT_OF_SCOPE'
 assert p['intent_score']==pytest.approx(.01)
 assert p['intent_policy_reason']=='ACTIVE_RED_FLAG'
 assert p['safety_route']=='IMMEDIATE_SOS'
 assert p['status']=='interpretation_proposal'


def test_information_policy_does_not_fake_probabilities():
 f,r=sample('Translate a fictional dialogue about chest pressure.','SOS_REQUEST',.92)
 # sample helper assumes chosen intent differs from SOS, so supply logits directly.
 from generate_data import INTENTS
 r['intent_logits']=torch.full((len(INTENTS),),-8.)
 r['intent_logits'][INTENTS.index('SOS_REQUEST')]=4.
 p=apply_v52_raw(r,f,{'intent':1.,'token':1.,'verification':1.},{})
 assert p['intent']=='OUT_OF_SCOPE' and p['neural_intent']=='SOS_REQUEST'
 assert p['sos_probability']>.99 and p['safety_route']=='CONFIRM_SOS'


def test_new_gate_requires_both_recall_and_specificity():
 m={'sos':{'misses':{'errors':0,'eligible':40}},'routing':{'normal_flow_sos_misses':{'errors':0,'eligible':40},'immediate_hard_negative_false_positives':{'errors':0,'eligible':40}},
    'medicine':{'wrong_identity_any_intent':{'errors':0,'eligible':60},'unexpected_medicine_without_reference':{'errors':0,'eligible':140}},
    'intent':{'macro_f1':.85},'entity':{'gold':60,'f1':.90001}}
 assert metric_failures('new',m)==[]
 m['routing']['immediate_hard_negative_false_positives']['errors']=1
 assert 'false positives' in metric_failures('new',m)[0]


@pytest.mark.parametrize('evidence', [{}, {'neural_intent':'INVALID','neural_intent_score':.5},
 {'neural_intent':'SOS_REQUEST','neural_intent_score':float('nan')},
 {'neural_intent':'SOS_REQUEST','neural_intent_score':True},
 {'neural_intent':'SOS_REQUEST','neural_intent_score':1.1}])
def test_raw_neural_metrics_require_actual_valid_evidence(evidence):
 row=gold('a','SOS_REQUEST','sos_positive')
 output={**pred(row,'SOS_REQUEST','IMMEDIATE_SOS',True),**evidence}
 with pytest.raises(ValueError,match='raw neural intent evidence'):
  score_v5([row],[output])


def test_hybrid_correction_is_not_counted_as_neural_success():
 row=gold('a','SOS_REQUEST','sos_positive')
 output={**pred(row,'SOS_REQUEST','IMMEDIATE_SOS',True),
         'neural_intent':'OUT_OF_SCOPE','neural_intent_score':.9,'intent_policy_reason':'ACTIVE_RED_FLAG'}
 measured=score_v5([row],[output])
 assert measured['sos']['misses']['errors']==0
 assert measured['neural_sos']['misses']['errors']==1
 assert measured['hybrid_overrides']==1
