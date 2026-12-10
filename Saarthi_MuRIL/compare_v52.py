"""Compare frozen v5.2 with actual v5.1, including the same newly reserved set.

Run only after train_v52, calibrate_v52 and evaluate_v52 complete. This script
never updates weights, thresholds, data, references or inference rules.
"""
import argparse
import json
from pathlib import Path

from compare_v3_v4 import bind_outputs, write_failures
from evaluate_v5 import score_v5 as legacy_score, sha
from evaluate_v51 import provenance as v51_provenance
from evaluate_v52 import DATASETS, provenance, verify_release, score_v5 as hybrid_score
from generate_data import ROOT, read_rows


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def exact(reference, prediction):
    def spans(row):
        return sorted((e['label'], e['start'], e['end']) for e in row['entities'])
    return reference['intent'] == prediction['intent'] and spans(reference) == spans(prediction)


def fraction(value):
    return f"{value['errors']}/{value['eligible']}"


def per_language(rows, predictions, scorer=legacy_score):
    result = {}
    for language in sorted({r['language'] for r in rows}):
        refs = [r for r in rows if r['language'] == language]
        ids = {r['id'] for r in refs}
        result[language] = scorer(refs, [p for p in predictions if p['id'] in ids])
    return result


def baseline(output):
    """Actual v5.1 inference after v5.2 selection is frozen."""
    import torch
    from predict_v51 import SaarthiMuRILV51
    torch.set_num_threads(6)
    provenance(ROOT / 'model_v52')
    evidence = v51_provenance(ROOT / 'model_v51')
    rows = read_rows(ROOT / DATASETS['v52_untouched'])
    reader = SaarthiMuRILV51(ROOT / 'model_v51')
    predictions = bind_outputs(rows, reader.predict_many([r['text'] for r in rows]))
    path = output / 'v51_new400_predictions.jsonl'
    path.write_text(''.join(json.dumps(p, ensure_ascii=False, allow_nan=False) + '\n' for p in predictions))
    write_failures(output / 'v51_new400_failures.csv', rows, predictions, regression=False)
    if evidence != v51_provenance(ROOT / 'model_v51'):
        raise ValueError('Baseline inputs changed during inference')
    report = {'model': 'v5.1', 'reference': DATASETS['v52_untouched'],
              'reference_sha256': sha(ROOT / DATASETS['v52_untouched']),
              'predictions': path.name, 'predictions_sha256': sha(path),
              'evidence': evidence, 'metrics': legacy_score(rows, predictions),
              'by_language': per_language(rows, predictions)}
    dump(output / 'v51_new400_baseline.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'reports/v52_comparison')
    parser.add_argument('--reuse-baseline', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    current_path = ROOT / 'reports/v52_evaluation/evaluation.json'
    current = json.loads(current_path.read_text())
    if current['evidence'] != provenance(ROOT / 'model_v52'):
        raise ValueError('Stale v5.2 evaluation')
    gate = verify_release(current_path)
    if any(reason.startswith('Invalid/missing evidence:') for reason in gate['failures']):
        raise ValueError('Cannot compare invalid v5.2 evaluation evidence')
    previous_path = ROOT / 'reports/v51_evaluation/evaluation.json'
    previous = json.loads(previous_path.read_text())
    if previous['evidence'] != v51_provenance(ROOT / 'model_v51'):
        raise ValueError('Stale historical v5.1 evaluation')
    new_baseline = (json.loads((args.output / 'v51_new400_baseline.json').read_text())
                    if args.reuse_baseline else baseline(args.output))
    if new_baseline['evidence'] != v51_provenance(ROOT / 'model_v51'):
        raise ValueError('Stale v5.1 baseline evidence')
    comparison = {'version': '5.2', 'fresh_set': 'v52_untouched', 'datasets': {},
                  'v52_evaluation_sha256': sha(current_path),
                  'v51_evaluation_sha256': sha(previous_path),
                  'gate': gate}
    for name, relative in DATASETS.items():
        refs = read_rows(ROOT / relative)
        v52 = current['datasets'][name]
        new_path = current_path.parent / v52['predictions']
        if sha(new_path) != v52['predictions_sha256'] or sha(ROOT / relative) != v52['reference_sha256']:
            raise ValueError(f'V5.2 evidence mismatch: {name}')
        v52_predictions = read_rows(new_path)
        if hybrid_score(refs, v52_predictions) != v52['metrics']:
            raise ValueError(f'V5.2 score mismatch: {name}')
        if per_language(refs, v52_predictions, hybrid_score) != v52['by_language']:
            raise ValueError(f'V5.2 language score mismatch: {name}')
        if name == 'v52_untouched':
            v51 = new_baseline
            old_path = args.output / v51['predictions']
        else:
            old_name = 'v51_untouched' if name == 'v51_previous_285' else name
            v51 = previous['datasets'][old_name]
            old_path = previous_path.parent / v51['predictions']
        if sha(old_path) != v51['predictions_sha256'] or sha(ROOT / relative) != v51['reference_sha256']:
            raise ValueError(f'Baseline evidence mismatch: {name}')
        v51_predictions = read_rows(old_path)
        if legacy_score(refs, v51_predictions) != v51['metrics']:
            raise ValueError(f'Baseline score mismatch: {name}')
        if per_language(refs, v51_predictions) != v51['by_language']:
            raise ValueError(f'Baseline language score mismatch: {name}')
        old = {p['id']: p for p in v51_predictions}
        new = {p['id']: p for p in v52_predictions}
        transitions = {'corrected': [], 'regressed': [], 'still_failed': []}
        for row in refs:
            before, after = exact(row, old[row['id']]), exact(row, new[row['id']])
            key = 'corrected' if not before and after else 'regressed' if before and not after else 'still_failed' if not after else None
            if key:
                transitions[key].append({'id': row['id'], 'text': row['text'], 'language': row['language'],
                                         'expected': row, 'v51': old[row['id']], 'v52': new[row['id']]})
        comparison['datasets'][name] = {
            'role': 'new untouched synthetic holdout' if name == 'v52_untouched' else 'development-exposed regression',
            'v51': v51['metrics'], 'v52': v52['metrics'],
            'per_language_v51': v51['by_language'], 'per_language_v52': v52['by_language'],
            'transition_counts': {key: len(value) for key, value in transitions.items()},
            'transitions_file': f'{name}_transitions.json'}
        dump(args.output / f'{name}_transitions.json', transitions)
    dump(args.output / 'comparison.json', comparison)
    lines = ['# Saarthi MuRIL v5.2 measured comparison', '',
             'Each cell shows v5.1 → v5.2. v5.2 intent metrics describe the hybrid proposal pipeline; raw neural intent is reported separately.', '',
             '| Dataset | Intent macro F1 | Exact entity F1 | Fully correct | Wrong medicine | Hybrid SOS misses | Immediate hard-negative FPs |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for name, data in comparison['datasets'].items():
        a, b = data['v51'], data['v52']
        lines.append(f"| {name} | {a['intent']['macro_f1']:.2%} → {b['intent']['macro_f1']:.2%} | "
                     f"{a['entity']['f1']:.2%} → {b['entity']['f1']:.2%} | {a['joint_correct']} → {b['joint_correct']}/{b['examples']} | "
                     f"{fraction(a['medicine']['wrong_identity_any_intent'])} → {fraction(b['medicine']['wrong_identity_any_intent'])} | "
                     f"{fraction(a['sos']['misses'])} → {fraction(b['sos']['misses'])} | "
                     f"{fraction(a['routing']['immediate_hard_negative_false_positives'])} → {fraction(b['routing']['immediate_hard_negative_false_positives'])} |")
    lines += ['', '## Raw neural model, confirmation and lookup diagnostics', '',
              '| Dataset | Raw neural intent F1 | Raw neural SOS misses | NORMAL_FLOW SOS misses | Hard-negative confirmations | Lookup correct | Corrected / regressed commands |',
              '|---|---:|---:|---:|---:|---:|---:|']
    for name, data in comparison['datasets'].items():
        m = data['v52']; lookup = m['intent']['by_label']['MEDICATION_LOOKUP']; t = data['transition_counts']
        lines.append(f"| {name} | {m['neural_intent']['macro_f1']:.2%} | {fraction(m['neural_sos']['misses'])} | "
                     f"{fraction(m['routing']['normal_flow_sos_misses'])} | {fraction(m['routing']['hard_negative_confirmation_routes'])} | "
                     f"{lookup['tp']}/{lookup['gold']} | {t['corrected']} / {t['regressed']} |")
    lines += ['', '## Release gate', '', f"Passed: **{comparison['gate']['passed']}**", '']
    lines += ['- ' + item for item in comparison['gate']['failures']]
    lines += ['', 'Only the 400-command v5.2 set was newly reserved. All earlier sets are exposed regressions. The new set has 20 correlated synthetic wording families, 40 commands per intent and 80 per language; it is not independent real-speaker or clinical validation.',
              'No references were relabelled, and no thresholds, rules or weights were changed after opening the holdout. Predictions remain confirmation-required proposals and execute no care actions.', '']
    (args.output / 'comparison.md').write_text('\n'.join(lines))
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
