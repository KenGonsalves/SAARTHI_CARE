from copy import deepcopy
import json
import pytest
import torch
from evaluate_v51 import metric_failures, verify_release
from predict_v5 import apply_v5_raw
from predict_v51 import apply_v51_raw
from test_v5_inference import sample
from generate_data import BIO, ROOT, read_rows
from diagnose_holdout import diagnose

TEMPERATURES={'intent':1.,'token':1.,'verification':1.}

@pytest.mark.parametrize('probability,route',[(.349,'NORMAL_FLOW'),(.3501,'CONFIRM_SOS'),(.849,'CONFIRM_SOS'),(.8501,'IMMEDIATE_SOS')])
def test_existing_sos_thresholds_remain_identical(probability,route):
    # Log/softmax round-trips can cross an exact boundary by one float32 ULP
    # on different CPU kernels. Exact scalar boundaries are tested directly
    # in test_v5_safety_router; this integration test stays inside each zone.
    feature,raw=sample('No chest pain now',sos_probability=probability)
    before=deepcopy(raw)
    old=apply_v5_raw(raw,feature,TEMPERATURES,{})
    new=apply_v51_raw(raw,feature,TEMPERATURES,{})
    assert new['safety_route']==old['safety_route']==route
    assert new['sos_probability']==old['sos_probability']
    assert all(torch.equal(raw[k],before[k]) for k in raw)


def test_deterministic_emergency_not_overridden_by_medicine_resolution():
    feature,raw=sample('I cannot breathe, took Dolo',intent='CLARIFY',sos_probability=.01)
    result=apply_v51_raw(raw,feature,TEMPERATURES,{})
    assert result['safety_route']=='IMMEDIATE_SOS'
    assert result['status']=='interpretation_proposal'
    assert result['development_next_step']=='show_immediate_sos_and_direct_control'


def test_medicine_recovery_has_explicit_confirmation_metadata():
    feature,raw=sample('Take Qevamol 275mg tablet',intent='MEDICATION_LOOKUP',sos_probability=.01)
    result=apply_v51_raw(raw,feature,TEMPERATURES,{})
    assert result['requires_medicine_confirmation']
    assert result['requires_user_confirmation']
    assert result['entities'][0]['text']=='Qevamol 275mg tablet'
    assert 'MEDICINE_IDENTITY_CONFIRMATION' in result['clarification']['reason_codes']


def metrics():
    return {'sos':{'misses':{'errors':0,'eligible':40}},'routing':{'normal_flow_sos_misses':{'errors':0,'eligible':40}},
            'medicine':{'wrong_identity_any_intent':{'errors':2,'eligible':60},'unexpected_medicine_without_reference':{'errors':0,'eligible':140}},
            'intent':{'macro_f1':.85},'entity':{'gold':60,'f1':.90001}}


def test_exact_requested_gate_boundaries():
    m=metrics()
    assert metric_failures('v5_fresh_200',m)==[]
    m['entity']['f1']=.90
    assert len(metric_failures('v5_fresh_200',m))==1
    m=metrics();m['medicine']['wrong_identity_any_intent']['errors']=3
    assert 'exceeds 2' in metric_failures('v5_fresh_200',m)[0]
    m=metrics();m['sos']['misses']['errors']=1
    assert 'SOS misses' in metric_failures('v5_fresh_200',m)[0]
    m=metrics();m['intent']['macro_f1']=.84999
    assert 'below .85' in metric_failures('v5_fresh_200',m)[0]


def test_absent_evidence_fails_closed(tmp_path):
    result=verify_release(tmp_path/'missing.json')
    assert not result['passed']
    assert 'Invalid/missing evidence' in result['failures'][0]


def test_saved_v5_diagnosis_has_exactly_fifteen_primary_causes():
    report=diagnose(read_rows(ROOT/'data_v5/fresh_holdout.jsonl'),read_rows(ROOT/'reports/v5_evaluation/predictions/v5_v5_fresh_holdout.jsonl'))
    assert len(report['wrong_medicine_errors'])==15
    assert sum(report['primary_causes'].values())==15
    assert report['per_intent']['MEDICATION_LOOKUP']['recall']==.2
    assert report['primary_causes']['b_non_drug_qualifier_tagged_as_medicine']==14


def test_frozen_new_holdout_covers_all_ten_intents():
    from generate_data import INTENTS
    from build_v51_data import sha
    manifest=json.loads((ROOT/'data_v51/manifest.json').read_text())
    fresh=ROOT/'data_v51/fresh_holdout.jsonl'
    assert sha(fresh)==manifest['splits']['fresh_holdout']['sha256']
    assert set(r['intent'] for r in read_rows(fresh))==set(INTENTS)
    assert sha(ROOT/'safety_router.py')==manifest['sources']['safety_router.py']



def test_ui_reports_v51_calibration():
    from types import SimpleNamespace
    from serve_ui import reader_status
    value=reader_status(SimpleNamespace(config={'model_release':'5.1'},calibration={}))
    assert value['model_release']=='5.1' and value['calibrated']
