"""Avoid contradictory auxiliary labels while preserving the source dataset."""
import copy
import hashlib
import json
import pytest
import torch
import train_v4
from train_v4 import annotate_features, filter_role_conflicts


def test_legacy_conflicting_distractor_is_ignored_without_editing_row():
    row={'id':'legacy-example','intent':'MEDICATION_TAKEN','text':'nine thirty Briveta Junior and Medora',
         'entities':[{'label':'TIME','start':0,'end':11,'text':'nine thirty'},
                     {'label':'MEDICINE','start':30,'end':36,'text':'Medora'}],
         'candidate_medicines':[{'label':'MEDICINE','start':5,'end':26,'text':'thirty Briveta Junior','target':False},
                               {'label':'MEDICINE','start':30,'end':36,'text':'Medora','target':True}]}
    original=copy.deepcopy(row); features=[{'row':row}]
    ignored=filter_role_conflicts(features)
    assert row==original
    assert len(ignored)==1 and ignored[0]['conflicting_gold'][0]['label']=='TIME'
    assert features[0]['row']['candidate_medicines']==[original['candidate_medicines'][1]]


def test_non_conflicting_candidates_keep_balanced_role_supervision():
    row={'id':'new-example','intent':'MEDICATION_TAKEN','entities':[{'label':'MEDICINE','start':4,'end':8}],
         'candidate_medicines':[{'start':0,'end':3,'target':False},{'start':4,'end':8,'target':True}]}
    item={'row':row,'offsets':[(0,3),(4,6),(6,8)],'word_ids':[0,1,1],'tags':torch.tensor([0,1,2])}
    assert filter_role_conflicts([item])==[]
    annotate_features([item])
    assert item['roles'].tolist()==[0.,1.,1.]
    assert item['role_weights'].tolist()==[1.,.5,.5]


def test_false_candidate_overlapping_target_is_not_supervised_as_negative():
    row={'id':'conflict','intent':'MEDICATION_TAKEN','entities':[{'label':'MEDICINE','start':4,'end':8}],
         'candidate_medicines':[{'start':4,'end':8,'target':False}]}
    item={'row':row}
    assert len(filter_role_conflicts([item]))==1
    assert item['row']['candidate_medicines']==[]


def test_holdout_modified_with_manifest_rewritten_still_fails_independent_freeze(tmp_path,monkeypatch):
    monkeypatch.setattr(train_v4,'ROOT',tmp_path)
    data=tmp_path/'data_v4';data.mkdir()
    splits={}
    for name in ('train','validation','fresh_holdout'):
        payload=b'changed holdout\n' if name=='fresh_holdout' else b'rows\n'
        (data/f'{name}.jsonl').write_bytes(payload)
        splits[name]={'sha256':hashlib.sha256(payload).hexdigest()}
    frozen={'sha256':hashlib.sha256(b'original reserved holdout\n').hexdigest()}
    (data/'fresh_holdout_frozen.json').write_text(json.dumps(frozen))
    (data/'manifest.json').write_text(json.dumps({'splits':splits,'fresh_holdout_frozen':frozen}))
    with pytest.raises(ValueError,match='independent pretraining freeze'):
        train_v4.input_integrity(data,tmp_path/'unused_checkpoint')
