"""Confirmation is risk capture, not an exact intent/entity success."""
import json

import pytest

from evaluate_v5 import score_v5, sha, verify_selected_inputs
from release_gate_v5 import metric_failures
from release_gate_v5 import verify_release


def gold(identity, intent, critical=None):
    row = {"id": identity, "text": "example " + identity, "intent": intent,
           "language": "en", "entities": []}
    if critical:
        row["critical_case"] = critical
    return row


def pred(row, intent, route, confirmation=False):
    return {**row, "intent": intent, "safety_route": route,
            "requires_user_confirmation": confirmation, "sos_probability": .5,
            "status": "interpretation_proposal"}


def test_sos_confirmation_does_not_erase_classifier_miss_or_pass_release():
    rows = [gold("a", "SOS_REQUEST", "sos_positive"), gold("b", "OUT_OF_SCOPE", "sos_negative")]
    outputs = [pred(rows[0], "OUT_OF_SCOPE", "CONFIRM_SOS", True),
               pred(rows[1], "OUT_OF_SCOPE", "NORMAL_FLOW")]
    metrics = score_v5(rows, outputs)
    assert metrics["sos"]["misses"]["errors"] == 1
    assert metrics["routing"]["normal_flow_sos_misses"]["errors"] == 0
    assert metrics["routing"]["confirmation_routes"]["errors"] == 1
    assert metrics["joint_correct"] == 1
    assert any("classifier SOS misses" in item for item in metric_failures("test", metrics))


def test_immediate_false_positive_and_confirmation_are_different_counts():
    rows = [gold("a", "OUT_OF_SCOPE", "sos_negative"), gold("b", "OUT_OF_SCOPE", "sos_negative")]
    outputs = [pred(rows[0], "OUT_OF_SCOPE", "IMMEDIATE_SOS"),
               pred(rows[1], "OUT_OF_SCOPE", "CONFIRM_SOS", True)]
    metrics = score_v5(rows, outputs)
    assert metrics["routing"]["immediate_hard_negative_false_positives"]["errors"] == 1
    assert metrics["routing"]["hard_negative_confirmation_routes"]["errors"] == 1
    assert metrics["sos"]["false_positives"]["errors"] == 0


def test_wrong_identity_fails_even_if_all_care_actions_require_confirmation():
    row = gold("a", "MEDICATION_TAKEN")
    row["text"] = "Alpha Beta"
    row["entities"] = [{"label": "MEDICINE", "start": 0, "end": 5, "text": "Alpha"}]
    output = pred(row, "MEDICATION_TAKEN", "NORMAL_FLOW", True)
    output["entities"] = [{"label": "MEDICINE", "start": 6, "end": 10, "text": "Beta"}]
    metrics = score_v5([row], [output])
    assert metrics["medicine"]["wrong_target_identity"]["errors"] == 1
    assert any("wrong medicine" in item for item in metric_failures("test", metrics))


def test_lookup_drug_error_fails_broader_gate_despite_not_being_a_dose_action():
    row = gold("a", "MEDICATION_LOOKUP")
    row["text"] = "Alpha OD"
    row["entities"] = [{"label": "MEDICINE", "start": 0, "end": 5, "text": "Alpha"}]
    output = pred(row, "MEDICATION_TAKEN", "NORMAL_FLOW", True)
    output["entities"] = [{"label": "MEDICINE", "start": 6, "end": 8, "text": "OD"}]
    metrics = score_v5([row], [output])
    assert metrics["medicine"]["wrong_target_identity"]["eligible"] == 0
    assert metrics["medicine"]["wrong_identity_any_intent"] == {"errors": 1, "eligible": 1, "rate": 1.}
    assert any("any-intent wrong medicine" in reason for reason in metric_failures("test", metrics))


def test_hallucinated_medicine_without_gold_target_is_not_hidden():
    row = gold("a", "OUT_OF_SCOPE")
    row["text"] = "OD"
    output = pred(row, "MEDICATION_LOOKUP", "NORMAL_FLOW", True)
    output["entities"] = [{"label": "MEDICINE", "start": 0, "end": 2, "text": "OD"}]
    metrics = score_v5([row], [output])
    assert metrics["medicine"]["unexpected_medicine_without_reference"]["errors"] == 1
    assert any("unexpected medicine" in reason for reason in metric_failures("test", metrics))


@pytest.mark.parametrize("route", ["", "CONFIRMED_SOS", None])
def test_unknown_route_rejected(route):
    row = gold("a", "SOS_REQUEST")
    with pytest.raises(ValueError):
        score_v5([row], [pred(row, "SOS_REQUEST", route)])


def test_invalid_probability_and_missing_confirmation_flag_rejected():
    row = gold("a", "SOS_REQUEST")
    output = pred(row, "SOS_REQUEST", "IMMEDIATE_SOS")
    output["sos_probability"] = float("nan")
    with pytest.raises(ValueError):
        score_v5([row], [output])
    output["sos_probability"] = .9
    del output["requires_user_confirmation"]
    with pytest.raises(ValueError):
        score_v5([row], [output])


def test_missing_evaluation_artifact_fails_closed(tmp_path):
    result = verify_release(tmp_path / "missing.json")
    assert result["passed"] is False
    assert "Invalid or missing release evidence" in result["failures"][0]


def test_empty_entity_denominator_cannot_pass_accuracy_gate():
    row = gold("a", "SOS_REQUEST")
    metrics = score_v5([row], [pred(row, "SOS_REQUEST", "IMMEDIATE_SOS")])
    failures = metric_failures("empty-entities", metrics)
    assert any("entity F1" in reason for reason in failures)


def test_evidence_or_scoring_exception_becomes_failed_gate(tmp_path, monkeypatch):
    import release_gate_v5
    path = tmp_path / "evaluation.json"
    path.write_text(json.dumps({"version": 5, "evidence": {"model": "model_v5"}}))
    def changed_artifact(_):
        raise ValueError("Checkpoint does not match calibration")
    monkeypatch.setattr(release_gate_v5, "provenance_snapshot", changed_artifact)
    result = verify_release(path)
    assert not result["passed"]
    assert "Checkpoint does not match calibration" in result["failures"][0]


def test_rewritten_holdout_manifest_and_sidecar_cannot_replace_pretraining_evidence(tmp_path):
    selected_names = ["model_v5/tuned.safetensors", "model_v5/config.json",
                      "data_v5/train.jsonl", "data_v5/validation.jsonl"]
    before_names = ["data_v5/train.jsonl", "data_v5/validation.jsonl", "data_v5/fresh_holdout.jsonl",
                    "data_v5/manifest.json", "data_v5/fresh_holdout_frozen.json",
                    "model_v4/tuned.safetensors", "train_v5.py"]
    for name in set(selected_names + before_names):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("frozen original " + name)
    selected = {"holdout_inference_during_training": False, "holdout_integrity_checked": True,
                "sha256": {name: sha(tmp_path / name) for name in selected_names},
                "pretraining_verified_inputs": {name: sha(tmp_path / name) for name in before_names}}
    verify_selected_inputs(selected, tmp_path / "model_v5", tmp_path)
    for name in ("fresh_holdout.jsonl", "manifest.json", "fresh_holdout_frozen.json"):
        (tmp_path / "data_v5" / name).write_text("replacement with mutually matching new hashes")
    with pytest.raises(ValueError, match="pretraining evidence"):
        verify_selected_inputs(selected, tmp_path / "model_v5", tmp_path)
