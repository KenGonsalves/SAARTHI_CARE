"""Audit matching is ID-bound and never gives partial spans exact-match credit."""
import pytest

from audit_v3_for_v4 import compare_spans, join_by_id, primary_cause


def span(start, end, label='WELLNESS'):
    return {'start':start,'end':end,'label':label}


def test_exact_match_is_reserved_before_partial_matching():
    detail=compare_spans([span(0,5),span(6,10)],[span(0,5),span(6,9)])
    assert len(detail['exact'])==1
    assert len(detail['partial'])==1
    assert not detail['missing'] and not detail['extra']


def test_fragmented_prediction_does_not_match_one_gold_twice():
    detail=compare_spans([span(0,10)],[span(0,4),span(5,10)])
    assert len(detail['partial'])==1 and len(detail['extra'])==1
    assert not detail['exact']


def test_wrong_label_and_disjoint_spans():
    detail=compare_spans([span(0,5,'TIME'),span(10,15,'DATE')],[span(0,5,'DATE'),span(20,23)])
    assert len(detail['wrong_label'])==1 and len(detail['missing'])==1 and len(detail['extra'])==1


def test_global_matching_maximizes_one_to_one_overlap():
    detail=compare_spans([span(0,10),span(11,20)],[span(8,13),span(0,6)])
    assert len(detail['partial'])==2
    assert not detail['missing'] and not detail['extra']


def test_primary_cause_is_single_and_intent_has_priority():
    detail=compare_spans([span(0,10)],[span(0,4),span(5,10)])
    assert primary_cause({'intent':'A'},{'intent':'B'},detail)=='intent_confusion'
    assert primary_cause({'intent':'A'},{'intent':'A'},detail)=='entity_boundary_or_fragmentation'


def test_ids_are_joined_not_assumed_to_match_order():
    refs=[{'id':'a','text':'first','entities':[]},{'id':'b','text':'second','entities':[]}]
    preds=[{'id':'b','text':'second','entities':[]},{'id':'a','text':'first','entities':[]}]
    assert [p['id'] for _,p in join_by_id(refs,preds)]==['a','b']
    preds[0]['text']='different'
    with pytest.raises(ValueError,match='text disagrees'):join_by_id(refs,preds)


def test_missing_duplicate_and_entity_text_mismatch_are_rejected():
    refs=[{'id':'a','text':'first','entities':[]}]
    with pytest.raises(ValueError,match='IDs differ'):join_by_id(refs,[])
    with pytest.raises(ValueError,match='Duplicate'):join_by_id(refs,refs+refs)
    with pytest.raises(ValueError,match='offsets'):
        join_by_id(refs,[{'id':'a','entities':[{'start':0,'end':2,'text':'xx','label':'TIME'}]}])
