"""Contract, BIO, grouping, target-supervision and preview safety tests."""
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from transformers import BertConfig, BertModel

from build_v3_data import check_groups, render_v3
from generate_data import BIO, INTENTS, ROOT, read_rows
from predict import development_next_step
from train import save_delta
from train_v3 import annotate_features
from v3_model import JointMuRILV3, apply_policy, collect_raw, predict_v3_features, restore_v3, save_v3


def example():
    text='Take Zovra 20 mg tablet, in ten minutes.'
    offsets=[(0,0),(0,4),(5,7),(7,10),(11,13),(14,16),(17,23),(23,24),(25,27),(28,31),(32,39),(39,40),(0,0)]
    words=[None,0,1,1,2,3,4,5,6,7,8,9,None]
    tags=['O','O','B-MEDICINE','I-MEDICINE','I-MEDICINE','I-MEDICINE','I-MEDICINE','I-MEDICINE','O','B-DURATION','I-DURATION','O','O']
    logits=torch.full((len(offsets),len(BIO)),-20.)
    for index,tag in enumerate(tags):logits[index,BIO.index(tag)]=20
    probabilities=torch.zeros(len(INTENTS));probabilities[INTENTS.index('MEDICATION_SNOOZE')]=1
    feature={'row':{'id':'independent-test','text':text},'offsets':offsets,'word_ids':words}
    raw={'probabilities':probabilities,'emissions':logits,'roles':torch.ones(len(offsets)),'decoded':{}}
    return feature,raw


def test_subwords_strength_form_and_duration_reconstruct_exactly():
    feature,raw=example()
    result=apply_policy(raw,feature,.2,1.)
    assert result['entities']==[
        {'label':'MEDICINE','start':5,'end':23,'text':'Zovra 20 mg tablet'},
        {'label':'DURATION','start':28,'end':39,'text':'ten minutes'}]
    assert apply_policy(raw,feature,.3,1.)==result


def test_unsupported_has_no_entities_even_when_bio_head_predicts_names():
    feature,raw=example();raw['probabilities'].zero_();raw['probabilities'][INTENTS.index('OUT_OF_SCOPE')]=1
    assert apply_policy(raw,feature,.2,1.)['entities']==[]


@pytest.mark.parametrize('intent,entities,expected',[
 ('SOS_REQUEST',[], 'show_sos_confirmation_and_direct_control'),
 ('LOCATION_SHARE',[], 'confirm_recipient_and_location_consent'),
 ('MEDICATION_TAKEN',[{'label':'MEDICINE'}], 'confirm_active_dose'),
 ('MEDICATION_SKIP',[{'label':'MEDICINE'}], 'confirm_active_dose'),
 ('MEDICATION_SNOOZE',[{'label':'MEDICINE'}], 'confirm_active_dose'),
 ('MEDICATION_TAKEN',[], 'ask_which_dose'),
 ('MEDICATION_SKIP',[{'label':'MEDICINE'},{'label':'MEDICINE'}], 'ask_which_dose'),
 ('CLARIFY',[], 'ask_clarification'),
 ('OUT_OF_SCOPE',[], 'show_unsupported'),
 ('APPOINTMENT_LOOKUP',[], 'validate_read_with_care_service'),
 ('MEDICATION_LOOKUP',[], 'validate_read_with_care_service'),
 ('WELLNESS_REPORT',[{'label':'WELLNESS'}], 'confirm_wellness_entry'),
 ('WELLNESS_REPORT',[], 'ask_wellness_detail'),
])
def test_no_silent_actions_in_preview(intent,entities,expected):
    assert development_next_step({'intent':intent,'entities':entities})==expected


def test_unknown_intent_is_rejected():
    with pytest.raises(ValueError):development_next_step({'intent':'MAKE_PAYMENT','entities':[]})


@pytest.mark.parametrize('field',['template_group','synthetic_profile_id'])
def test_group_leakage_is_rejected(field):
    a={'id':'one','text':'First sentence',field:'same'}
    b={'id':'two','text':'Different sentence',field:'same'}
    with pytest.raises(ValueError,match='crosses splits'):check_groups({'train':[a],'validation':[b]})


def test_case_punctuation_normalized_text_leakage_is_rejected():
    with pytest.raises(ValueError,match='Repeated text'):
        check_groups({'train':[{'id':'a','text':'A dose!'}],'test':[{'id':'b','text':'a dose'}]})


def test_render_marks_only_target_and_preserves_multiword_offsets():
    text,entities,candidates=render_v3('{D} untouched; log {M} at {TIME}.',
      {'D':'old pill','M':'new pill 20 mg','TIME':'7 PM'},'MEDICATION_TAKEN')
    assert [e['text'] for e in entities]==['new pill 20 mg','7 PM']
    assert [c['target'] for c in candidates]==[False,True]
    assert all(text[e['start']:e['end']]==e['text'] for e in entities+candidates)


def test_target_supervision_distinguishes_distractor():
    row={'intent':'MEDICATION_TAKEN','candidate_medicines':[
      {'start':0,'end':3,'target':False},{'start':4,'end':8,'target':True}]}
    feature={'row':row,'offsets':[(0,3),(4,6),(6,8)],'word_ids':[0,1,1],'tags':torch.tensor([0,1,2])}
    annotate_features([feature])
    assert feature['roles'].tolist()==[0.,1.,1.]
    assert feature['role_weights'].tolist()==[1.,.5,.5]


@pytest.fixture
def tiny_model(tmp_path):
    config=BertConfig(vocab_size=32,hidden_size=16,num_hidden_layers=2,num_attention_heads=2,intermediate_size=24)
    with patch('train.BertModel.from_pretrained',side_effect=lambda *a,**k:BertModel(config,add_pooling_layer=False)):
        model=JointMuRILV3(str(tmp_path),tail_layers=1)
    return model


def test_checkpoint_round_trip_and_key_validation(tiny_model,tmp_path):
    path=tmp_path/'tuned.safetensors';save_v3(tiny_model,path)
    expected=copy.deepcopy(tiny_model.target.state_dict())
    with torch.no_grad():
        for p in tiny_model.target.parameters():p.add_(2)
    restore_v3(tiny_model,path)
    assert all(torch.equal(value,tiny_model.target.state_dict()[key]) for key,value in expected.items())
    save_delta(tiny_model,path,True)
    with pytest.raises(ValueError,match='checkpoint keys'):restore_v3(tiny_model,path)
    tiny_model.warm_start(path)


def test_raw_prediction_supports_cached_and_uncached_prefix(tiny_model):
    tiny_model.eval();tiny_model.freeze_prefix()
    item={'row':{'id':'sample','text':'abc'},'ids':torch.tensor([1,2,3]),'offsets':[(0,0),(0,3),(0,0)],'word_ids':[None,0,None]}
    raw=collect_raw(tiny_model,[item],2,0,torch.device('cpu'))
    with torch.no_grad():item['prefix']=tiny_model.prefix(item['ids'][None,:],torch.ones(1,3,dtype=torch.bool))[0]
    cached=collect_raw(tiny_model,[item],2,0,torch.device('cpu'))
    assert torch.allclose(raw[0]['probabilities'],cached[0]['probabilities'])
    assert predict_v3_features(tiny_model,[item],2,0,torch.device('cpu'),.3,1.)[0]['id']=='sample'
    assert collect_raw(tiny_model,[],2,0,torch.device('cpu'))==[]


def test_packaged_data_is_disjoint_and_frozen_files_match():
    import hashlib
    manifest=json.loads((ROOT/'data_v3/manifest.json').read_text())
    parts={s:read_rows(ROOT/'data_v3'/f'{s}.jsonl') for s in ('train','validation','novel_test','test','challenge')}
    parts['release']=read_rows(ROOT/'model_v2/release_references.jsonl')
    assert check_groups(parts)['exact_text_overlap']==0
    for name,expected in manifest['frozen_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected
    assert (ROOT/'data_v3/test.jsonl').read_bytes()==(ROOT/'data_v2/test.jsonl').read_bytes()
