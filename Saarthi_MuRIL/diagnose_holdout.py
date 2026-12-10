"""Audit frozen predictions by ID/text; distinguish spurious spans from drug targeting."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path

from evaluate_v5 import score_v5, sha
from generate_data import ROOT, read_rows


def overlaps(first: dict, second: dict) -> bool:
    return min(first["end"], second["end"]) > max(first["start"], second["start"])


def diagnose(references: list[dict], predictions: list[dict]) -> dict:
    """Use exactly the release scorer's all-intent identity definition."""
    metrics = score_v5(references, predictions)  # Strict ID, text and span validation.
    indexed = {row["id"]: row for row in predictions}
    intents = {}
    for name, values in metrics["intent"]["by_label"].items():
        intents[name] = {**values,
                        "precision": values["tp"] / values["predicted"] if values["predicted"] else 0.,
                        "recall": values["tp"] / values["gold"] if values["gold"] else 0.}
    errors = []
    confusion = Counter()
    for reference in references:
        prediction = indexed[reference["id"]]
        confusion[(reference["intent"], prediction["intent"])] += 1
        gold = [e for e in reference["entities"] if e["label"] == "MEDICINE"]
        actual = [e for e in prediction["entities"] if e["label"] == "MEDICINE"]
        wrong = [e for e in actual if not any(overlaps(e, g) for g in gold)]
        if not gold or not wrong:
            continue
        # Candidate annotations distinguish an actual distractor medicine from OD,
        # half-tablet qualifiers etc. They are diagnostic evidence, never inference input.
        distractors = [e for e in reference.get("candidate_medicines", []) if not e.get("target")]
        if any(any(overlaps(e, d) for d in distractors) for e in wrong):
            cause = "c_wrong_target_retained"
            note = "A real distractor was retained; v5 has no fuzzy resolver. Target filtering only runs for action intents."
        elif all(any(overlaps(e, a) for a in reference.get("verification_entities", [])) for e in wrong):
            cause = "b_non_drug_qualifier_tagged_as_medicine"
            note = "Dosage/frequency text leaked into MEDICINE; not an unseen-brand substitution."
        else:
            cause = "b_other_non_target_span_review"
            note = "Disjoint false-positive span; inspect raw stages before assigning a mechanism."
        errors.append({"id": reference["id"], "language": reference["language"], "text": reference["text"],
                       "expected_intent": reference["intent"], "predicted_intent": prediction["intent"],
                       "expected_medicines": gold, "predicted_medicines": actual,
                       "wrong_spans": wrong, "missing_gold": [g for g in gold if not any(overlaps(g, p) for p in actual)],
                       "primary_cause": cause, "note": note})
    return {"metrics": metrics, "per_intent": intents,
            "confusion": [{"expected": a, "predicted": b, "count": n} for (a, b), n in sorted(confusion.items())],
            "wrong_medicine_errors": errors, "primary_causes": dict(Counter(e["primary_cause"] for e in errors)),
            "definition": "Disjoint MEDICINE prediction when a gold medicine exists. Missing/truncated brands alone are separate errors, not counted as wrong identities.",
            "label_note": "The repository label is MEDICINE; MEDICATION is not a model entity label."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, default=ROOT / "data_v5/fresh_holdout.jsonl")
    parser.add_argument("--predictions", type=Path, default=ROOT / "reports/v5_evaluation/predictions/v5_v5_fresh_holdout.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "reports/v51_diagnostics")
    args = parser.parse_args()
    report = diagnose(read_rows(args.references), read_rows(args.predictions))
    report["inputs"] = {str(p.relative_to(ROOT)): sha(p) for p in (args.references, args.predictions)}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "diagnostics.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    errors = report["wrong_medicine_errors"]
    with (args.output / "wrong_medicine_cases.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(errors[0]) if errors else ["id"])
        writer.writeheader()
        writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                          for key, value in row.items()} for row in errors)
    print(json.dumps({"per_intent": report["per_intent"], "primary_causes": report["primary_causes"],
                      "wrong_cases": len(errors), "metrics": report["metrics"]["intent"]}, indent=2))


if __name__ == "__main__":
    main()
