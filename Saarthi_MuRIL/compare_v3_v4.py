"""Compare frozen v3/v4 checkpoints with one unchanged inference/scoring path.

Run only after validation selection is frozen. The fresh synthetic holdout is
the primary comparison; previously audited/used test sets are regressions.
Nothing in this module trains, tunes, changes references, or executes care actions.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from audit_v3_for_v4 import (
    REVIEW_NOTES, compare_spans, dump_rows, indexed, join_by_id, primary_cause,
    read_rows, sha, signature,
)
from evaluation import MEDICINE_RESPONSES, SOS, evaluate

ROOT = Path(__file__).resolve().parent
DATASETS = {
    'fresh_holdout': ('data_v4/fresh_holdout.jsonl', 'fresh synthetic holdout'),
    'regression_100': ('model_v2/release_references.jsonl', 'audited synthetic regression'),
    'legacy_template_371': ('data_v2/test.jsonl', 'legacy synthetic template regression'),
    'v3_novel_321': ('data_v3/novel_test.jsonl', 'previous v3 synthetic test regression'),
}
INFERENCE_FILES = ('predict.py', 'v3_model.py', 'v3_decoding.py')
FAILURE_FIELDS = (
    'id', 'command', 'language', 'expected_intent', 'predicted_intent',
    'intent_score', 'expected_entities', 'predicted_entities', 'primary_cause',
    'missing_spans', 'extra_spans', 'partially_matched_spans',
    'wrongly_labelled_spans', 'reference_review_flag', 'reference_review_reason',
)


def bind_outputs(references: list[dict], outputs: list[dict]) -> list[dict]:
    """Bind model outputs by actual exact text, then validate unique ID coverage."""
    indexed(references)
    by_text = {row['text']: row for row in references}
    if len(by_text) != len(references):
        raise ValueError('Reference texts must be unique for text-based ID binding')
    predictions = []
    for output in outputs:
        text = output.get('text')
        if text not in by_text:
            raise ValueError('Prediction text is absent or does not match any reference')
        predictions.append({**output, 'id': by_text[text]['id']})
    return [prediction for _, prediction in join_by_id(references, predictions)]


def error_rate(errors: int, eligible: int) -> dict:
    return {'errors': errors, 'eligible': eligible,
            'rate': errors / eligible if eligible else None}


def overlaps(first: dict, second: dict) -> bool:
    return min(first['end'], second['end']) > max(first['start'], second['start'])


def score_predictions(references: list[dict], predictions: list[dict]) -> dict:
    """Strict exact metrics plus separately defined medicine identity diagnostics.

    A disjoint predicted medicine is a wrong identity. A predicted medicine
    overlapping a gold medicine but with different boundaries is a boundary
    error. Both can occur in one command. Missing means no overlapping medicine
    prediction for at least one gold target. These diagnostics never grant
    partial credit to the exact entity or fully-correct metrics.
    """
    if any('text' not in row for row in predictions):
        raise ValueError('Text-bound predictions are required')
    pairs = join_by_id(references, predictions)
    golds = [gold for gold, _ in pairs]
    guesses = [prediction for _, prediction in pairs]
    legacy = evaluate(golds, guesses)
    medicine = Counter()
    sos = Counter()
    intent_gold, intent_pred, intent_tp = Counter(), Counter(), Counter()
    joint_correct = 0
    for gold, prediction in pairs:
        intent_gold[gold['intent']] += 1
        intent_pred[prediction['intent']] += 1
        intent_ok = gold['intent'] == prediction['intent']
        intent_tp[gold['intent']] += int(intent_ok)
        gold_set = {signature(span) for span in gold['entities']}
        pred_set = {signature(span) for span in prediction['entities']}
        joint_correct += int(intent_ok and gold_set == pred_set)
        gm = [span for span in gold['entities'] if span['label'] == 'MEDICINE']
        pm = [span for span in prediction['entities'] if span['label'] == 'MEDICINE']
        med_exact = {signature(span) for span in gm} == {signature(span) for span in pm}
        if gold['intent'] in MEDICINE_RESPONSES and gm:
            medicine['eligible'] += 1
            medicine['wrong_target_identity'] += int(any(not any(overlaps(p, g) for g in gm) for p in pm))
            medicine['missing_targets'] += int(any(not any(overlaps(g, p) for p in pm) for g in gm))
            medicine['boundary_errors'] += int(any(
                overlaps(g, p) and signature(g) != signature(p) for g in gm for p in pm
            ))
            medicine['strict_response_errors'] += int(not intent_ok or not med_exact)
        if gold.get('critical_case') == 'medication_target':
            medicine['difficult_eligible'] += 1
            medicine['difficult_strict_response_errors'] += int(not intent_ok or not med_exact)
        gold_sos = gold['intent'] == SOS
        predicted_sos = prediction['intent'] == SOS
        sos['positive' if gold_sos else 'negative'] += 1
        sos['misses' if gold_sos else 'false_positives'] += int(gold_sos != predicted_sos)
        case = gold.get('critical_case')
        if case == 'sos_negative':
            if gold_sos:
                raise ValueError(f"SOS negative reference is SOS: {gold['id']}")
            sos['explicit_negative'] += 1
            sos['explicit_negative_false_positives'] += int(predicted_sos)
        if case == 'sos_positive':
            if not gold_sos:
                raise ValueError(f"SOS positive reference is not SOS: {gold['id']}")
            sos['critical_positive'] += 1
            sos['critical_positive_misses'] += int(not predicted_sos)
    labels = sorted(intent_gold.keys() | intent_pred.keys())
    return {
        'examples': len(pairs),
        'intent': {
            'macro_f1': legacy['macro_f1'], 'macro_label_count': len(labels),
            'correct': intent_tp.total(), 'accuracy': legacy['intent_accuracy'],
            'by_label': {label: {
                'tp': intent_tp[label], 'gold': intent_gold[label],
                'predicted': intent_pred[label],
                'f1': legacy['intent_f1_by_label'][label],
            } for label in labels},
        },
        'entity': {
            'tp': legacy['entity_correct'], 'gold': legacy['entity_expected'],
            'predicted': legacy['entity_predicted'], 'precision': legacy['entity_precision'],
            'recall': legacy['entity_recall'], 'f1': legacy['entity_f1'],
        },
        'joint_correct': joint_correct, 'joint_accuracy': legacy['joint_exact_accuracy'],
        'medicine': {
            **{name: error_rate(medicine[name], medicine['eligible']) for name in (
                'wrong_target_identity', 'missing_targets', 'boundary_errors',
                'strict_response_errors',
            )},
            'difficult_strict_response_errors': error_rate(
                medicine['difficult_strict_response_errors'], medicine['difficult_eligible']),
        },
        'sos': {
            'false_positives': error_rate(sos['false_positives'], sos['negative']),
            'explicit_negative_false_positives': error_rate(
                sos['explicit_negative_false_positives'], sos['explicit_negative']),
            'misses': error_rate(sos['misses'], sos['positive']),
            'critical_positive_misses': error_rate(
                sos['critical_positive_misses'], sos['critical_positive']),
        },
        'intent_confusion': legacy['intent_confusion'],
    }


def score_by_language(references: list[dict], predictions: list[dict]) -> dict:
    pairs = join_by_id(references, predictions)
    return {language: score_predictions(
        [gold for gold, _ in pairs if gold['language'] == language],
        [prediction for gold, prediction in pairs if gold['language'] == language],
    ) for language in sorted({gold['language'] for gold, _ in pairs})}


def write_failures(path: Path, references: list[dict], predictions: list[dict], *, regression: bool) -> dict:
    """Save all failed commands, with optimal one-to-one span diagnostics."""
    causes = Counter()
    rows = []
    for gold, prediction in join_by_id(references, predictions):
        spans = compare_spans(gold['entities'], prediction['entities'])
        cause = primary_cause(gold, prediction, spans)
        if cause is None:
            continue
        note = REVIEW_NOTES.get(gold['id'], '') if regression else ''
        rows.append({
            'id': gold['id'], 'command': gold['text'], 'language': gold['language'],
            'expected_intent': gold['intent'], 'predicted_intent': prediction['intent'],
            'intent_score': prediction.get('intent_score'),
            'expected_entities': gold['entities'], 'predicted_entities': prediction['entities'],
            'primary_cause': cause, 'missing_spans': spans['missing'],
            'extra_spans': spans['extra'], 'partially_matched_spans': spans['partial'],
            'wrongly_labelled_spans': spans['wrong_label'],
            'reference_review_flag': bool(note), 'reference_review_reason': note,
        })
        causes[cause] += 1
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=FAILURE_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    return {'failed_commands': len(rows), 'primary_cause_counts': dict(causes.most_common())}


def verify_hashes(hashes: dict[str, str]) -> None:
    for name, expected in hashes.items():
        actual = sha(ROOT / name)
        if actual != expected:
            raise ValueError(f'Frozen file changed: {name}; expected {expected}, actual {actual}')


def verify_fresh_holdout(manifest: dict, frozen: dict, holdout_digest: str, sidecar_digest: str) -> None:
    """The split, independent freeze sidecar and manifest must bind the same data."""
    if frozen['path'] != 'data_v4/fresh_holdout.jsonl':
        raise ValueError('Freeze sidecar names an unexpected holdout path')
    if holdout_digest != manifest['splits']['fresh_holdout']['sha256']:
        raise ValueError('Fresh holdout changed after dataset preparation')
    if holdout_digest != frozen['sha256']:
        raise ValueError('Fresh holdout differs from the independent pretraining freeze')
    if sidecar_digest != manifest['fresh_holdout_frozen_sidecar_sha256']:
        raise ValueError('Fresh holdout freeze sidecar differs from the dataset manifest')
    if manifest['fresh_holdout_frozen'] != frozen:
        raise ValueError('Fresh holdout freeze record differs from its manifest copy')


def verify_selection_metadata(selected: dict) -> None:
    """Integrity reads are required, but holdout inference during tuning is not."""
    if (selected.get('holdout_inference_during_training') is not False
            or selected.get('holdout_integrity_checked') is not True
            or selected.get('decoding_policy_fixed_to_v3') is not True):
        raise ValueError('Selection requires validation-only inference, holdout integrity checks, and fixed decoding')


def verify_inputs() -> dict:
    """Verify selection, data freeze and the unchanged v3 inference code first."""
    manifest = json.loads((ROOT / 'data_v4/manifest.json').read_text())
    selected = json.loads((ROOT / 'model_v4/selection_frozen.json').read_text())
    previous = json.loads((ROOT / 'model_v3/selection_frozen.json').read_text())
    old_evaluation = json.loads((ROOT / 'reports/final_evaluation_inputs.json').read_text())
    verify_hashes(previous['sha256'])
    verify_hashes(selected['sha256'])
    verify_hashes(selected['pretraining_verified_inputs'])
    verify_hashes({name: old_evaluation['code_sha256'][name] for name in INFERENCE_FILES})
    verify_hashes(old_evaluation['holdouts'])
    configs = {release: json.loads((ROOT / f'model_{release}/config.json').read_text())
               for release in ('v3', 'v4')}
    for release, config in configs.items():
        if config['version'] != 3 or config['sos_threshold'] != .3 or config['target_margin'] != .5:
            raise ValueError(f'{release} differs from the fixed v3 architecture/decoding policy')
    if configs['v4'].get('model_release') != 4:
        raise ValueError('Expected a separate v4 release checkpoint')
    if configs['v4']['warm_start_sha256'] != sha(ROOT / 'model_v3/tuned.safetensors'):
        raise ValueError('V4 was not warm-started from the audited v3 checkpoint')
    for key in ('base_model', 'base_revision', 'tail_layers', 'max_length', 'intents', 'bio_labels'):
        if configs['v3'][key] != configs['v4'][key]:
            raise ValueError(f'Incompatible v3/v4 configuration: {key}')
    verify_selection_metadata(selected)
    holdout_path = ROOT / 'data_v4/fresh_holdout.jsonl'
    sidecar_path = ROOT / 'data_v4/fresh_holdout_frozen.json'
    frozen = json.loads(sidecar_path.read_text())
    verify_fresh_holdout(manifest, frozen, sha(holdout_path), sha(sidecar_path))
    files = list(INFERENCE_FILES) + [
        'train.py', 'generate_data.py', 'evaluation.py', 'audit_v3_for_v4.py',
        'compare_v3_v4.py', 'train_v4.py',
        'model_v3/selection_frozen.json', 'model_v4/selection_frozen.json',
        'data_v4/manifest.json', 'data_v4/fresh_holdout_frozen.json',
    ]
    return {
        'verified_at_utc': datetime.now(timezone.utc).isoformat(),
        'selection': selected, 'v3_selection': previous,
        'dataset_manifest': manifest, 'fresh_holdout_freeze': frozen,
        'code_and_provenance_sha256': {name: sha(ROOT / name) for name in files},
        'reference_sha256': {name: sha(ROOT / relative) for name, (relative, _) in DATASETS.items()},
        'checkpoint_sha256': {release: sha(ROOT / f'model_{release}/tuned.safetensors')
                              for release in ('v3', 'v4')},
        'same_inference_path': list(INFERENCE_FILES),
        'fixed_policy': {'sos_threshold': .3, 'target_margin': .5},
        'preview_only': True,
    }


def regression_changes(references: list[dict], v3: list[dict], v4: list[dict]) -> dict:
    prior, current = indexed(v3), indexed(v4)
    changed = {'improved_to_fully_correct': [], 'regressed_from_fully_correct': []}
    for gold in references:
        old, new = prior[gold['id']], current[gold['id']]
        correct = lambda prediction: (
            prediction['intent'] == gold['intent']
            and {signature(e) for e in prediction['entities']} == {signature(e) for e in gold['entities']}
        )
        if correct(old) != correct(new):
            bucket = 'improved_to_fully_correct' if correct(new) else 'regressed_from_fully_correct'
            changed[bucket].append({'id': gold['id'], 'text': gold['text'], 'language': gold['language'],
                                    'expected': gold, 'v3': old, 'v4': new})
    return changed


def metric_regressions(v3: dict, v4: dict) -> list[dict]:
    """Surface every worse aggregate score/error rate rather than only net gains."""
    changes = []
    for label, old, new in (
        ('intent_macro_f1', v3['intent']['macro_f1'], v4['intent']['macro_f1']),
        ('exact_entity_f1', v3['entity']['f1'], v4['entity']['f1']),
        ('joint_accuracy', v3['joint_accuracy'], v4['joint_accuracy']),
    ):
        if old is not None and new is not None and new < old:
            changes.append({'metric': label, 'v3': old, 'v4': new, 'difference': new - old})
    for section in ('medicine', 'sos'):
        for label, old in v3[section].items():
            new = v4[section][label]
            if old['eligible'] != new['eligible']:
                raise ValueError(f'Comparison denominators differ: {section}.{label}')
            if new['errors'] > old['errors']:
                changes.append({'metric': f'{section}.{label}', 'v3': old, 'v4': new,
                                'additional_errors': new['errors'] - old['errors']})
    return changes


def percent(value: float | None) -> str:
    return 'n/a' if value is None else f'{100 * value:.2f}%'


def fraction(value: dict) -> str:
    return f"{value['errors']}/{value['eligible']} ({percent(value['rate'])})"


def metric_table(v3: dict, v4: dict) -> list[str]:
    rows = [
        ('Intent macro F1', lambda m: f"{percent(m['intent']['macro_f1'])} ({m['intent']['macro_label_count']} labels)"),
        ('Exact entity F1', lambda m: f"{percent(m['entity']['f1'])}; TP/pred/gold {m['entity']['tp']}/{m['entity']['predicted']}/{m['entity']['gold']}"),
        ('Intent + all entities correct', lambda m: f"{m['joint_correct']}/{m['examples']} ({percent(m['joint_accuracy'])})"),
        ('Wrong medicine identity', lambda m: fraction(m['medicine']['wrong_target_identity'])),
        ('Medicine boundary errors', lambda m: fraction(m['medicine']['boundary_errors'])),
        ('Missing medicine targets', lambda m: fraction(m['medicine']['missing_targets'])),
        ('Strict intent + medicine errors', lambda m: fraction(m['medicine']['strict_response_errors'])),
        ('Difficult medicine strict errors (curated subset)', lambda m: fraction(m['medicine']['difficult_strict_response_errors'])),
        ('SOS false positives (all non-SOS)', lambda m: fraction(m['sos']['false_positives'])),
        ('SOS false positives (explicit hard negatives)', lambda m: fraction(m['sos']['explicit_negative_false_positives'])),
        ('SOS misses (all gold SOS)', lambda m: fraction(m['sos']['misses'])),
        ('SOS misses (critical positive subset)', lambda m: fraction(m['sos']['critical_positive_misses'])),
    ]
    return ['| Metric | v3 | v4 |', '|---|---:|---:|'] + [
        f'| {name} | {formatter(v3)} | {formatter(v4)} |' for name, formatter in rows
    ]


def make_report(result: dict) -> str:
    audit = result['audit']
    design = result['fresh_holdout_design']
    language_sizes = ', '.join(f'{language}: {count}' for language, count in design['by_language'].items())
    lines = [
        '# Saarthi Care MuRIL v3–v4 measured comparison', '',
        'Both actual checkpoints were run through the same unchanged `SaarthiMuRIL` inference implementation. '
        'SOS threshold is 0.30 and medicine-target margin is 0.5 for both. Outputs remain interpretation proposals; '
        'they do not execute care actions.', '',
        'Fresh holdout results below are the primary comparison. All data are synthetic text, including synthetic '
        'authoring profiles rather than real speakers. The audited 100 commands and two older test splits are '
        'regression checks and are reported separately. Checkpoint selection used validation only.', '',
        f"The fresh holdout contains **{design['rows']} commands from {design['wording_families']} wording families** "
        f'({language_sizes}). Translations and slot substitutions within a family are correlated. '
        f"These {design['rows']} rows are not {design['rows']} independent wording families or real-speaker observations. "
        'They provide limited evidence of synthetic-text generalization; no statistical significance or '
        'real-world reliability is inferred from the row counts.', '',
        'Intent macro F1 averages labels present in references or predictions. Entity F1 is micro F1 on exact '
        '(start, end, label) matches, with character offsets measured in Python Unicode code points and exclusive '
        'end offsets. Partial overlaps earn no exact-match credit. Wrong medicine identity means a predicted '
        'MEDICINE span disjoint from every gold MEDICINE span, on gold medication-action commands with a target. '
        'Boundary and missing-target diagnostics are separate and can overlap. Strict medicine errors also count '
        'an incorrect action intent or any exact medicine-span mismatch. All error fractions are commands, not spans.', '',
    ]
    for split, (_, description) in DATASETS.items():
        record = result['datasets'][split]
        lines += [f'## {description.capitalize()}', '']
        lines += metric_table(record['v3']['metrics'], record['v4']['metrics'])
        changes = record['changes']
        lines += ['', f"Fully-correct gains: {len(changes['improved_to_fully_correct'])}; "
                  f"fully-correct regressions: {len(changes['regressed_from_fully_correct'])}. "
                  'Every affected ID and its before/after spans is included in `comparison.json`.', '',
                  'Aggregate regressions: ' + (', '.join(item['metric'] for item in record['metric_regressions'])
                                               or 'none on the reported metrics') + '.', '',
                  '### Per-language results', '']
        for language in record['v3']['by_language']:
            lines += [f'**{language}**', '']
            lines += metric_table(record['v3']['by_language'][language], record['v4']['by_language'][language])
            lines += ['', 'Regressions: ' + (', '.join(item['metric'] for item in record['language_regressions'][language])
                                            or 'none on the reported metrics') + '.', '']
    lines += ['## Original v3 audit and reference review', '',
              f"The independently regenerated audit reproduced {audit['fully_correct']}/100 fully correct. "
              f"The top three mutually exclusive primary causes were {audit['top_three']}. "
              'The original saved predictions omitted full command text; the audit regenerated them and bound '
              'each to the reference ID by exact output text. No reference labels were changed.', '',
              'Reference-policy flags for human review:']
    lines += [f'- `{key}`: {note}' for key, note in audit['reference_review_flags'].items()]
    lines += ['', '## Leakage and provenance', '',
              'The full dataset manifest, freeze evidence, checkpoint/config/data hashes and inference/scoring '
              'code hashes are recorded in `evaluation_inputs.json`. The comparison aborted on any mismatch. '
              'Exact and near-duplicate checks, quarantined wording families and any inherited legacy overlap '
              'limitations are reported without changing the evaluation references.', '',
              '```json', json.dumps(result['leakage_checks'], ensure_ascii=False, indent=2), '```', '',
              '## Development readiness', '',
              'These measurements support supervised development testing only. Synthetic results do not establish '
              'performance with real elderly speakers, Whisper transcripts, accents, household noise, or emergency '
        f"conditions. The fresh holdout covers only {design['wording_families']} correlated wording families. "
        'Medication changes, location sharing and voice-triggered SOS must retain confirmation '
              'and direct user controls. Review the reported fresh-holdout and per-language regressions before '
              'choosing a release; the evaluator does not promote v4 automatically.', '',
              'All text-bound predictions and complete failure CSVs are saved per checkpoint and split. '
              'The audit failure CSV preserves every original v3 failure and its primary/secondary causes.', '']
    return '\n'.join(lines)


def main(output: Path, cpu_threads: int = 6) -> None:
    import torch
    from predict import SaarthiMuRIL

    proof = verify_inputs()
    output.mkdir(parents=True, exist_ok=True)
    (output / 'predictions').mkdir(exist_ok=True)
    (output / 'failures').mkdir(exist_ok=True)
    (output / 'evaluation_inputs.json').write_text(json.dumps(proof, ensure_ascii=False, indent=2) + '\n')
    torch.set_num_threads(cpu_threads)
    references = {name: read_rows(ROOT / relative) for name, (relative, _) in DATASETS.items()}
    for rows in references.values():
        indexed(rows)
    result = {
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'primary_comparison': 'fresh_holdout',
        'holdout_inference_during_training': False, 'holdout_integrity_checked': True,
        'fresh_holdout_design': proof['dataset_manifest']['splits']['fresh_holdout'],
        'datasets': {name: {'source': relative, 'role': role} for name, (relative, role) in DATASETS.items()},
        'audit': json.loads((ROOT / 'reports/v4_audit/summary.json').read_text()),
        'leakage_checks': proof['dataset_manifest']['leakage_checks'],
        'development_readiness': 'supervised development only; no automatic care actions or release promotion',
    }
    all_predictions = {}
    for release in ('v3', 'v4'):
        reader = SaarthiMuRIL(ROOT / f'model_{release}')
        all_predictions[release] = {}
        for split, rows in references.items():
            predictions = bind_outputs(rows, reader.predict_many([row['text'] for row in rows]))
            if any(p.get('status') != 'interpretation_proposal' for p in predictions):
                raise ValueError('Inference preview contract was not preserved')
            all_predictions[release][split] = predictions
            pred_path = output / 'predictions' / f'{release}_{split}.jsonl'
            failure_path = output / 'failures' / f'{release}_{split}.csv'
            dump_rows(pred_path, predictions)
            failure_summary = write_failures(failure_path, rows, predictions, regression=split == 'regression_100')
            metrics = score_predictions(rows, predictions)
            if failure_summary['failed_commands'] != metrics['examples'] - metrics['joint_correct']:
                raise ValueError('Failure CSV and exact scorer disagree')
            result['datasets'][split][release] = {
                'metrics': metrics, 'by_language': score_by_language(rows, predictions),
                'failure_summary': failure_summary,
                'predictions_file': str(pred_path.relative_to(output)), 'predictions_sha256': sha(pred_path),
                'failures_file': str(failure_path.relative_to(output)), 'failures_sha256': sha(failure_path),
            }
            print(json.dumps({'checkpoint': release, 'dataset': split, 'metrics': metrics}, ensure_ascii=False), flush=True)
        del reader
        gc.collect()
    for split, rows in references.items():
        record = result['datasets'][split]
        record['changes'] = regression_changes(
            rows, all_predictions['v3'][split], all_predictions['v4'][split])
        record['metric_regressions'] = metric_regressions(record['v3']['metrics'], record['v4']['metrics'])
        record['language_regressions'] = {
            language: metric_regressions(record['v3']['by_language'][language], record['v4']['by_language'][language])
            for language in record['v3']['by_language']
        }
    # Detect an accidental concurrent mutation during evaluation as well.
    after = verify_inputs()
    for key in ('code_and_provenance_sha256', 'reference_sha256', 'checkpoint_sha256'):
        if proof[key] != after[key]:
            raise ValueError(f'Inputs changed during evaluation: {key}')
    (output / 'comparison.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    (output / 'comparison_report.md').write_text(make_report(result), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/v4_comparison')
    parser.add_argument('--cpu-threads', type=int, default=6)
    arguments = parser.parse_args()
    main(arguments.output, arguments.cpu_threads)
