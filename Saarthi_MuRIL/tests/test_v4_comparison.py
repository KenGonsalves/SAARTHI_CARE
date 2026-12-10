"""Exact scoring and medicine identity are separate, denominator-explicit checks."""
import pytest
from compare_v3_v4 import (
    bind_outputs, metric_regressions, score_by_language, score_predictions,
    verify_fresh_holdout, verify_selection_metadata,
)


def row(identity, intent='MEDICATION_TAKEN', spans=None, critical=None):
    result={'id':identity,'text':'Alpha Beta','language':'en','intent':intent,'entities':spans or []}
    if critical:result['critical_case']=critical
    return result


def entity(start,end,label='MEDICINE'):
    return {'start':start,'end':end,'label':label,'text':'Alpha Beta'[start:end]}


def test_partial_target_is_boundary_error_not_wrong_medicine():
    gold=row('a',spans=[entity(0,5)])
    guess=row('a',spans=[entity(0,3)])
    m=score_predictions([gold],[guess])
    assert m['medicine']['wrong_target_identity']=={'errors':0,'eligible':1,'rate':0.0}
    assert m['medicine']['boundary_errors']['errors']==1
    assert m['medicine']['strict_response_errors']['errors']==1
    assert m['medicine']['missing_targets']['errors']==0
    assert m['entity']['tp']==0 and m['entity']['gold']==1 and m['entity']['predicted']==1
    assert m['joint_correct']==0


def test_disjoint_medicine_is_wrong_target_and_correct_target_is_missing():
    m=score_predictions([row('a',spans=[entity(0,5)])],[row('a',spans=[entity(6,10)])])
    assert m['medicine']['wrong_target_identity']['errors']==1
    assert m['medicine']['missing_targets']['errors']==1
    assert m['medicine']['boundary_errors']['errors']==0


def test_correct_plus_distractor_is_wrong_target_without_missing_target():
    m=score_predictions([row('a',spans=[entity(0,5)])],[row('a',spans=[entity(0,5),entity(6,10)])])
    assert m['medicine']['wrong_target_identity']['errors']==1
    assert m['medicine']['missing_targets']['errors']==0
    assert m['entity']['f1']==pytest.approx(2/3)


def test_sos_full_and_explicit_subset_denominators():
    gold=[row('a','SOS_REQUEST',critical='sos_positive'),row('b','OUT_OF_SCOPE',critical='sos_negative'),row('c','CLARIFY')]
    pred=[row('a','CLARIFY'),row('b','SOS_REQUEST'),row('c','SOS_REQUEST')]
    m=score_predictions(gold,pred)
    assert m['sos']['false_positives']=={'errors':2,'eligible':2,'rate':1.0}
    assert m['sos']['explicit_negative_false_positives']=={'errors':1,'eligible':1,'rate':1.0}
    assert m['sos']['misses']=={'errors':1,'eligible':1,'rate':1.0}


def test_zero_denominators_are_null_not_success_rates():
    m=score_predictions([row('a','OUT_OF_SCOPE')],[row('a','OUT_OF_SCOPE')])
    assert m['medicine']['wrong_target_identity']['rate'] is None
    assert m['sos']['misses']['rate'] is None


def test_lookup_medicine_excluded_from_action_target_denominator():
    m=score_predictions([row('a','MEDICATION_LOOKUP',[entity(0,5)])],[row('a','MEDICATION_LOOKUP',[entity(6,10)])])
    assert m['medicine']['wrong_target_identity']['eligible']==0
    assert m['entity']['f1']==0.0


def test_id_binding_uses_actual_text_and_rejects_missing_text():
    references=[row('id_a')]
    result=bind_outputs(references,[{'text':'Alpha Beta','intent':'OUT_OF_SCOPE','entities':[]}])
    assert result[0]['id']=='id_a'
    with pytest.raises(ValueError):bind_outputs(references,[{'intent':'OUT_OF_SCOPE','entities':[]}])
    with pytest.raises(ValueError):bind_outputs(references,[{'text':'different','intent':'OUT_OF_SCOPE','entities':[]}])


def test_mismatched_prediction_text_rejected_before_scoring():
    gold=row('a');pred=row('a');pred['text']='different'
    with pytest.raises(ValueError):score_predictions([gold],[pred])


def test_duplicate_outputs_and_missing_ids_rejected():
    references=[row('id_a')]
    output={'text':'Alpha Beta','intent':'OUT_OF_SCOPE','entities':[]}
    with pytest.raises(ValueError):bind_outputs(references,[output,output])
    with pytest.raises(ValueError):bind_outputs(references,[])


def test_language_scores_use_the_same_identity_rule_and_denominators():
    gold=[row('a',spans=[entity(0,5)]),row('b','SOS_REQUEST')]
    gold[1]['language']='mr'
    pred=[row('a',spans=[entity(0,3)]),row('b','CLARIFY')]
    result=score_by_language(gold,pred)
    assert result['en']['medicine']['boundary_errors']['errors']==1
    assert result['en']['medicine']['wrong_target_identity']['errors']==0
    assert result['mr']['sos']['misses']=={'errors':1,'eligible':1,'rate':1.0}


def test_regression_listing_includes_entity_and_safety_losses():
    gold=[row('a','SOS_REQUEST',[entity(0,5)])]
    good=score_predictions(gold,[row('a','SOS_REQUEST',[entity(0,5)])])
    bad=score_predictions(gold,[row('a','CLARIFY')])
    names={entry['metric'] for entry in metric_regressions(good,bad)}
    assert {'exact_entity_f1','joint_accuracy','sos.misses'} <= names


def test_independent_fresh_holdout_freeze_must_match_actual_data_and_manifest():
    frozen={'path':'data_v4/fresh_holdout.jsonl','sha256':'data_hash'}
    manifest={'splits':{'fresh_holdout':{'sha256':'data_hash'}},
              'fresh_holdout_frozen_sidecar_sha256':'sidecar_hash',
              'fresh_holdout_frozen':frozen}
    verify_fresh_holdout(manifest,frozen,'data_hash','sidecar_hash')
    with pytest.raises(ValueError):verify_fresh_holdout(manifest,frozen,'changed','sidecar_hash')
    with pytest.raises(ValueError):verify_fresh_holdout(manifest,frozen,'data_hash','changed')
    with pytest.raises(ValueError):verify_fresh_holdout(manifest,{**frozen,'sha256':'changed'},'data_hash','sidecar_hash')
    with pytest.raises(ValueError):verify_fresh_holdout({**manifest,'fresh_holdout_frozen':{}},frozen,'data_hash','sidecar_hash')


def test_selection_metadata_distinguishes_integrity_reads_from_holdout_inference():
    selected={'holdout_inference_during_training':False,'holdout_integrity_checked':True,
              'decoding_policy_fixed_to_v3':True}
    verify_selection_metadata(selected)
    for key in selected:
        with pytest.raises(ValueError):
            verify_selection_metadata({**selected,key:not selected[key]})
        incomplete={name:value for name,value in selected.items() if name!=key}
        with pytest.raises(ValueError):verify_selection_metadata(incomplete)
    with pytest.raises(ValueError):
        verify_selection_metadata({'test_access_during_training':False,'decoding_policy_fixed_to_v3':True})
