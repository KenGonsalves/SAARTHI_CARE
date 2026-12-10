"""Fail a v5 release on missing evidence, any SOS miss, wrong drug, or entity F1 <=90%."""
import argparse
import json
import math
from pathlib import Path

from evaluate_v5 import BENCHMARKS, provenance_snapshot, score_v5, sha
from generate_data import ROOT, read_rows


def metric_failures(name: str, metrics: dict) -> list[str]:
    failures = []
    checks = (
        ("classifier SOS misses", metrics["sos"]["misses"]),
        ("NORMAL_FLOW SOS misses", metrics["routing"]["normal_flow_sos_misses"]),
        ("wrong medicine identities", metrics["medicine"]["wrong_target_identity"]),
        ("any-intent wrong medicine identities", metrics["medicine"]["wrong_identity_any_intent"]),
    )
    for description, value in checks:
        if value["eligible"] <= 0:
            failures.append(f"{name}: no eligible examples for {description}")
        elif value["errors"] > 0:
            failures.append(f"{name}: {description} {value['errors']}/{value['eligible']}")
    unexpected = metrics["medicine"]["unexpected_medicine_without_reference"]
    if unexpected["errors"] > 0:
        failures.append(f"{name}: unexpected medicine without reference {unexpected['errors']}/{unexpected['eligible']}")
    entity_f1 = metrics["entity"]["f1"]
    if (not isinstance(entity_f1, (int, float)) or not math.isfinite(entity_f1)
            or metrics["entity"]["gold"] <= 0 or entity_f1 <= .90):
        display = f"{100*entity_f1:.2f}%" if isinstance(entity_f1, (int, float)) else "undefined"
        failures.append(f"{name}: exact entity F1 must exceed 90%; measured {display}")
    return failures


def verify_release(report_path: Path) -> dict:
    """Recompute scores from bound predictions; never trust editable counters alone."""
    failures = []
    try:
        report_path = Path(report_path).resolve()
        report = json.loads(report_path.read_text())
        proof = provenance_snapshot(ROOT / report["evidence"]["model"])
        if report["version"] != 5 or report["evidence"] != proof:
            raise ValueError("Evaluation evidence no longer matches code/model/calibration/data")
        required = {*BENCHMARKS, "v5_fresh_holdout"}
        if set(report["datasets"]) != required:
            raise ValueError("Both required regressions and the reserved v5 holdout must be present")
        for name in sorted(required):
            record = report["datasets"][name]
            expected_reference = BENCHMARKS[name][0] if name in BENCHMARKS else "data_v5/fresh_holdout.jsonl"
            if record["reference"] != expected_reference:
                raise ValueError(f"Unexpected reference for {name}")
            reference = ROOT / expected_reference
            predictions = (report_path.parent / record["predictions"]).resolve()
            if not predictions.is_relative_to(report_path.parent):
                raise ValueError("Predictions must be inside the evaluation directory")
            if sha(reference) != record["reference_sha256"] or sha(predictions) != record["predictions_sha256"]:
                raise ValueError(f"Prediction/reference hash mismatch for {name}")
            measured = score_v5(read_rows(reference), read_rows(predictions))
            if measured != record["metrics"]:
                raise ValueError(f"Saved metrics do not match actual predictions for {name}")
            failures.extend(metric_failures(name, measured))
    except (OSError, KeyError, TypeError, ValueError, RuntimeError) as error:
        failures.append(f"Invalid or missing release evidence: {error}")
    return {"passed": not failures, "failures": failures,
            "policy": {"max_classifier_sos_misses": 0, "max_normal_flow_sos_misses": 0,
                       "max_wrong_medicine_identity": 0, "max_any_intent_wrong_medicine_identity": 0,
                       "max_unexpected_medicine_without_reference": 0, "exact_entity_f1_must_exceed": .90},
            "production_ready_claim": False,
            "scope": "Synthetic text release evidence; real-speaker and clinical validation remain separate."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", nargs="?", type=Path, default=ROOT / "reports/v5_evaluation/evaluation.json")
    args = parser.parse_args()
    result = verify_release(args.report)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
