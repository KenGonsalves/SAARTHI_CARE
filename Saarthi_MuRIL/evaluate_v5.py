"""Evaluate fixed regressions and a separately reserved v5 synthetic holdout."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

from compare_v3_v4 import bind_outputs, score_predictions, write_failures
from generate_data import ROOT, read_rows

BENCHMARKS = {
    "regression_100": ("model_v2/release_references.jsonl", 100,
                       "1ee347c88c2110f3d8c551825e14e27663eed2f471de9ec34f0d51fa6b930195"),
    "hard_280": ("data_v4/fresh_holdout.jsonl", 280,
                 "1b89842c09653931d594c4ad354abd28d3d994deb0f636178f81a0c2d2c5f8cc"),
}
ROUTES = {"IMMEDIATE_SOS", "CONFIRM_SOS", "NORMAL_FLOW"}
CODE_FILES = (
    "predict_v5.py", "v5_model.py", "v5_decoding.py", "safety_router.py",
    "medication_normalizer.py", "calibrate_v5.py", "evaluate_v5.py",
    "release_gate_v5.py", "train.py", "v3_model.py", "v3_decoding.py",
    "predict.py", "generate_data.py", "compare_v3_v4.py", "audit_v3_for_v4.py",
    "train_v5.py", "evaluation.py",
)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fraction(errors: int, eligible: int) -> dict:
    return {"errors": errors, "eligible": eligible, "rate": errors / eligible if eligible else None}


def verify_selected_inputs(selection: dict, model: Path, root: Path = ROOT) -> None:
    """Bind first evaluation to the pretraining evidence, not a rewritten manifest."""
    root = root.resolve()
    prefix = str(model.resolve().relative_to(root))
    if (selection.get("holdout_inference_during_training") is not False
            or selection.get("holdout_integrity_checked") is not True):
        raise ValueError("Selection must prove holdout exclusion and integrity checks")
    selected_required = {f"{prefix}/tuned.safetensors", f"{prefix}/config.json",
                         "data_v5/train.jsonl", "data_v5/validation.jsonl"}
    before_required = {"data_v5/train.jsonl", "data_v5/validation.jsonl",
                       "data_v5/fresh_holdout.jsonl", "data_v5/manifest.json",
                       "data_v5/fresh_holdout_frozen.json", "model_v4/tuned.safetensors", "train_v5.py"}
    for group, required in (("sha256", selected_required), ("pretraining_verified_inputs", before_required)):
        recorded = selection.get(group, {})
        if not required.issubset(recorded):
            raise ValueError(f"Incomplete selected checkpoint evidence: {group}")
        for relative, expected in recorded.items():
            path = (root / relative).resolve()
            if not path.is_relative_to(root) or sha(path) != expected:
                raise ValueError(f"Artifact differs from selected/pretraining evidence: {relative}")


def score_v5(references: list[dict], predictions: list[dict]) -> dict:
    """Exact classifier scores plus explicitly separate routing diagnostics."""
    metrics = score_predictions(references, predictions)
    indexed = {row["id"]: row for row in predictions}
    paired = [(row, indexed[row["id"]]) for row in references]
    for _, prediction in paired:
        probability = prediction.get("sos_probability")
        if (isinstance(probability, bool) or not isinstance(probability, (int, float))
                or not math.isfinite(probability) or not 0 <= probability <= 1):
            raise ValueError("Missing or invalid calibrated SOS probability")
        if prediction.get("safety_route") not in ROUTES:
            raise ValueError("Missing or invalid safety route")
        if not isinstance(prediction.get("requires_user_confirmation"), bool):
            raise ValueError("Missing boolean confirmation flag")
        if prediction.get("status") != "interpretation_proposal":
            raise ValueError("Prediction must remain a non-executing interpretation proposal")
    sos = [(r, p) for r, p in paired if r["intent"] == "SOS_REQUEST"]
    non_sos = [(r, p) for r, p in paired if r["intent"] != "SOS_REQUEST"]
    negative = [(r, p) for r, p in non_sos if r.get("critical_case") == "sos_negative"]

    medicine_rows = []
    no_medicine_rows = []
    for reference, prediction in paired:
        expected = [e for e in reference["entities"] if e["label"] == "MEDICINE"]
        actual = [e for e in prediction["entities"] if e["label"] == "MEDICINE"]
        (medicine_rows if expected else no_medicine_rows).append((expected, actual))
    wrong_any = sum(
        any(not any(min(p["end"], g["end"]) > max(p["start"], g["start"])
                    for g in expected) for p in actual)
        for expected, actual in medicine_rows
    )
    metrics["medicine"]["wrong_identity_any_intent"] = fraction(wrong_any, len(medicine_rows))
    metrics["medicine"]["unexpected_medicine_without_reference"] = fraction(
        sum(bool(actual) for _, actual in no_medicine_rows), len(no_medicine_rows))

    def count(rows, route):
        return sum(p["safety_route"] == route for _, p in rows)

    metrics["full_end_to_end"] = {
        "correct": metrics["joint_correct"], "eligible": len(references),
        "accuracy": metrics["joint_accuracy"],
        "definition": "Exact classifier intent and every entity; confirmation is not a correct prediction or executed care action.",
    }
    metrics["routing"] = {
        "route_counts": dict(sorted(Counter(p["safety_route"] for _, p in paired).items())),
        "normal_flow_sos_misses": fraction(count(sos, "NORMAL_FLOW"), len(sos)),
        "immediate_sos_capture": fraction(count(sos, "IMMEDIATE_SOS"), len(sos)),
        "immediate_or_confirm_sos_capture": fraction(len(sos) - count(sos, "NORMAL_FLOW"), len(sos)),
        "immediate_non_sos_false_positives": fraction(count(non_sos, "IMMEDIATE_SOS"), len(non_sos)),
        "immediate_hard_negative_false_positives": fraction(count(negative, "IMMEDIATE_SOS"), len(negative)),
        "confirmation_routes": fraction(count(paired, "CONFIRM_SOS"), len(paired)),
        "hard_negative_confirmation_routes": fraction(count(negative, "CONFIRM_SOS"), len(negative)),
        "any_user_confirmation": fraction(sum(p["requires_user_confirmation"] for _, p in paired), len(paired)),
    }
    return metrics


def provenance_snapshot(model: Path) -> dict:
    """Require actual v5 weights/calibration and the original benchmark bytes."""
    from calibrate_v5 import load_calibration

    model = model.resolve()
    if not model.is_relative_to(ROOT.resolve()):
        raise ValueError("Evaluation model must be inside this project for portable evidence.")
    config = json.loads((model / "config.json").read_text())
    if config.get("version") != 5 or config.get("model_release") != 5:
        raise ValueError("Release evidence requires an actual v5 checkpoint")
    weights = model / config["deploy_default"]
    selected = json.loads((model / "selection_frozen.json").read_text())
    verify_selected_inputs(selected, model)
    if selected.get("selected") != config:
        raise ValueError("Model configuration differs from validation-selected configuration")
    load_calibration(model / "calibration.json", weights, ROOT / "data_v5/validation.jsonl")
    manifest = json.loads((ROOT / "data_v5/manifest.json").read_text())
    for split in ("train", "validation", "fresh_holdout"):
        if sha(ROOT / f"data_v5/{split}.jsonl") != manifest["splits"][split]["sha256"]:
            raise ValueError(f"V5 {split} changed after preparation")
    frozen_file = ROOT / "data_v5/fresh_holdout_frozen.json"
    frozen = json.loads(frozen_file.read_text())
    if (frozen["sha256"] != sha(ROOT / "data_v5/fresh_holdout.jsonl")
            or manifest["fresh_holdout_frozen"] != frozen
            or manifest["fresh_holdout_frozen_sidecar_sha256"] != sha(frozen_file)):
        raise ValueError("Independent v5 holdout freeze mismatch")
    files = [ROOT / name for name in CODE_FILES]
    for relative, size, expected in BENCHMARKS.values():
        path = ROOT / relative
        if sha(path) != expected or len(read_rows(path)) != size:
            raise ValueError(f"Original regression changed: {relative}")
        files.append(path)
    files += [model / name for name in ("config.json", "selection_frozen.json", "calibration.json")]
    files += [weights, ROOT / "data_v5/manifest.json", frozen_file]
    files += [ROOT / f"data_v5/{split}.jsonl" for split in ("train", "validation", "fresh_holdout")]
    return {"model": str(model.relative_to(ROOT)),
            "sha256": {str(path.relative_to(ROOT)): sha(path) for path in files},
            "calibration_verified": True,
            "benchmark_roles": {"regression_100": "development-exposed regression",
                                "hard_280": "development-exposed regression",
                                "v5_fresh_holdout": "reserved before v5 tuning; synthetic family-held-out"}}


def report_markdown(report: dict) -> str:
    lines = ["# MuRIL v5 measured evaluation", "",
             "Classifier scores and safety-routing coverage are separate. A confirmation route is not a completed emergency intervention.",
             "Both the 100-command and 280-command sets are development-exposed regressions for v5. References are unchanged.", ""]
    for name, data in report["datasets"].items():
        m = data["metrics"]
        lines += [f"## {name}", "", "| Metric | Measured |", "|---|---:|"]
        lines += [f"| Intent macro F1 | {100*m['intent']['macro_f1']:.2f}% |",
                  f"| Exact-match entity F1 | {100*m['entity']['f1']:.2f}% (TP/pred/gold {m['entity']['tp']}/{m['entity']['predicted']}/{m['entity']['gold']}) |",
                  f"| Full intent + entity accuracy | {m['joint_correct']}/{m['examples']} ({100*m['joint_accuracy']:.2f}%) |"]
        for label, value in (
            ("Wrong medicine identity (legacy action-only scope)", m["medicine"]["wrong_target_identity"]),
            ("Wrong medicine identity (all medicine-bearing intents)", m["medicine"]["wrong_identity_any_intent"]),
            ("Unexpected medicine when reference has none", m["medicine"]["unexpected_medicine_without_reference"]),
            ("Medication boundary errors", m["medicine"]["boundary_errors"]),
            ("Missing medicine targets", m["medicine"]["missing_targets"]),
            ("Medication action or span errors", m["medicine"]["strict_response_errors"]),
            ("Classifier SOS misses", m["sos"]["misses"]),
            ("Classifier hard-negative SOS false positives", m["sos"]["explicit_negative_false_positives"]),
            ("NORMAL_FLOW SOS misses", m["routing"]["normal_flow_sos_misses"]),
            ("Immediate hard-negative false positives", m["routing"]["immediate_hard_negative_false_positives"]),
            ("Routed to SOS confirmation", m["routing"]["confirmation_routes"]),
            ("Any user confirmation required", m["routing"]["any_user_confirmation"]),
        ):
            lines.append(f"| {label} | {value['errors']}/{value['eligible']} |")
        lines += ["", "### Per-language results", "",
                  "| Language | Intent F1 | Exact entity F1 | Fully correct | Classifier SOS misses | Normal-flow misses | Wrong medicine (any intent) | Confirm SOS |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for language, value in data["by_language"].items():
            def fmt(v):
                return f"{v['errors']}/{v['eligible']}"
            lines.append(f"| {language} | {100*value['intent']['macro_f1']:.2f}% | {100*value['entity']['f1']:.2f}% | "
                         f"{value['joint_correct']}/{value['examples']} | {fmt(value['sos']['misses'])} | "
                         f"{fmt(value['routing']['normal_flow_sos_misses'])} | {fmt(value['medicine']['wrong_identity_any_intent'])} | "
                         f"{fmt(value['routing']['confirmation_routes'])} |")
        lines.append("")
    lines += ["## Release decision", "", "See `release_gate.json` for the independently recomputed, fail-closed release decision.",
              "Passing a finite synthetic regression suite does not establish production clinical safety or real-speaker accuracy. "
              "The v5 model and UI return proposals; they do not change care records, send alerts or place calls.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "model_v5")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/v5_evaluation")
    parser.add_argument("--cpu-threads", type=int, default=6)
    args = parser.parse_args()
    import torch
    from predict_v5 import SaarthiMuRILV5

    torch.set_num_threads(args.cpu_threads)
    proof = provenance_snapshot(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "predictions").mkdir(exist_ok=True)
    (args.output / "failures").mkdir(exist_ok=True)
    reader = SaarthiMuRILV5(args.model)
    paths = {name: relative for name, (relative, _, _) in BENCHMARKS.items()}
    paths["v5_fresh_holdout"] = "data_v5/fresh_holdout.jsonl"
    report = {"version": 5, "evidence": proof, "datasets": {}}
    for name, relative in paths.items():
        rows = read_rows(ROOT / relative)
        if not rows:
            raise ValueError("Empty evaluation dataset")
        outputs = bind_outputs(rows, reader.predict_many([row["text"] for row in rows]))
        predictions_file = args.output / "predictions" / f"v5_{name}.jsonl"
        predictions_file.write_text("".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in outputs))
        failure_file = args.output / "failures" / f"v5_{name}.csv"
        write_failures(failure_file, rows, outputs, regression=name == "regression_100")
        metrics = score_v5(rows, outputs)
        by_language = {}
        for language in sorted({row["language"] for row in rows}):
            subset = [row for row in rows if row["language"] == language]
            ids = {row["id"] for row in subset}
            by_language[language] = score_v5(subset, [row for row in outputs if row["id"] in ids])
        report["datasets"][name] = {
            "reference": relative, "reference_sha256": sha(ROOT / relative),
            "predictions": str(predictions_file.relative_to(args.output)), "predictions_sha256": sha(predictions_file),
            "failure_csv": str(failure_file.relative_to(args.output)), "metrics": metrics, "by_language": by_language,
        }
        print(json.dumps({"dataset": name, "metrics": metrics}, ensure_ascii=False), flush=True)
    if provenance_snapshot(args.model) != proof:
        raise ValueError("Code/model/data changed during evaluation")
    (args.output / "evaluation.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (args.output / "evaluation_report.md").write_text(report_markdown(report))
    from release_gate_v5 import verify_release
    gate = verify_release(args.output / "evaluation.json")
    (args.output / "release_gate.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(json.dumps(gate), flush=True)
    raise SystemExit(0 if gate["passed"] else 1)


if __name__ == "__main__":
    main()
