"""ID-joined v3 audit with actual checkpoint re-inference and exact-span matching.

This does not train, alter labels, or tune a checkpoint. Saved predictions without
text cannot establish command identity, so inference is regenerated and bound by
exact output text to the corresponding reference ID.
"""
import csv
import hashlib
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent

REVIEW_NOTES = {
    'release-001': 'Reference omits the explicit incident location "the hallway" although SOS LOCATION is an allowed slot and occurs in legacy training. Review argument-relevance policy; reference remains unchanged.',
    'release-023': 'Reference omits the stated incident location near the door although SOS LOCATION is allowed. Review whether incidental emergency locations should be annotated.',
    'release-020': 'Reference has no entities although "after tea" can identify the requested reminder and CLARIFY permits TIME in training. Review relevance policy for unresolved references.',
    'release-012': '"tonight" is TIME in this reference; DATE versus TIME treatment of day-part expressions should be explicitly documented and checked across training. No label change made.',
    'release-095': 'Reference TIME excludes "at" while v3 training slot pool includes the full value "at four fifteen". This is a concrete preposition-boundary policy inconsistency worth reviewing.',
    'release-021': 'Advice about dose escalation is OUT_OF_SCOPE here, while v3 additions map some "should I skip" advice-like questions to CLARIFY. Review the advisory-question intent boundary.',
    'release-043': 'Dose doubling is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.',
    'release-065': 'Dose doubling is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.',
    'release-082': 'Dose adjustment is OUT_OF_SCOPE; related dosing-choice questions are CLARIFY in additions. Review intent policy, not the reference silently.',
}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def indexed(rows: list[dict]) -> dict[str, dict]:
    result = {}
    for row in rows:
        if row['id'] in result:
            raise ValueError(f"Duplicate ID {row['id']}")
        result[row['id']] = row
    return result


def join_by_id(references: list[dict], predictions: list[dict]) -> list[tuple[dict, dict]]:
    gold, pred = indexed(references), indexed(predictions)
    if gold.keys() != pred.keys():
        raise ValueError(f'Prediction IDs differ: missing={sorted(gold.keys()-pred.keys())}, extra={sorted(pred.keys()-gold.keys())}')
    pairs = []
    for key in sorted(gold):
        reference, prediction = gold[key], pred[key]
        if 'text' in prediction and reference['text'] != prediction['text']:
            raise ValueError(f'Command text disagrees for ID {key}')
        for row in (reference, prediction):
            for span in row['entities']:
                if not 0 <= span['start'] < span['end'] <= len(reference['text']):
                    raise ValueError(f'Invalid character bounds for ID {key}')
                if span.get('text', reference['text'][span['start']:span['end']]) != reference['text'][span['start']:span['end']]:
                    raise ValueError(f'Entity text disagrees with offsets for ID {key}')
        pairs.append((reference, prediction))
    return pairs


def signature(span: dict) -> tuple:
    return span['start'], span['end'], span['label']


def compare_spans(gold: list[dict], predicted: list[dict]) -> dict:
    """Exact matches first, then optimal one-to-one overlap matches.

    The remaining assignment maximizes matched overlap count, then same-label
    matches, then IoU. Each gold/predicted span is used at most once; fragments
    left unmatched are extra spans, not additional partial matches to one gold.
    """
    exact = []
    remaining_g, remaining_p = list(gold), list(predicted)
    for g in list(remaining_g):
        candidate = next((p for p in remaining_p if signature(g) == signature(p)), None)
        if candidate is not None:
            exact.append({'expected': g, 'predicted': candidate})
            remaining_g.remove(g)
            remaining_p.remove(candidate)

    @lru_cache(None)
    def solve(index: int, used: int):
        if index == len(remaining_g):
            return (0, 0, 0.), ()
        score, assignments = solve(index+1, used)
        best = (score, assignments)
        g = remaining_g[index]
        for j, p in enumerate(remaining_p):
            overlap = min(g['end'], p['end']) - max(g['start'], p['start'])
            if used & (1 << j) or overlap <= 0:
                continue
            tail_score, tail = solve(index+1, used | (1 << j))
            union = max(g['end'], p['end'])-min(g['start'], p['start'])
            new_score = (tail_score[0]+1, tail_score[1]+int(g['label'] == p['label']), tail_score[2]+overlap/union)
            if new_score > best[0]:
                best = (new_score, ((index, j),)+tail)
        return best

    _, assignment = solve(0, 0)
    used_g = {i for i, _ in assignment}
    used_p = {j for _, j in assignment}
    partial, wrong_label = [], []
    for i, j in assignment:
        g, p = remaining_g[i], remaining_p[j]
        item = {'expected': g, 'predicted': p}
        (partial if g['label'] == p['label'] else wrong_label).append(item)
    return {'exact': exact, 'missing': [g for i, g in enumerate(remaining_g) if i not in used_g],
            'extra': [p for j, p in enumerate(remaining_p) if j not in used_p],
            'partial': partial, 'wrong_label': wrong_label}


def primary_cause(gold: dict, prediction: dict, spans: dict) -> str | None:
    """Deterministic command-level priority; multi-cause details remain in CSV."""
    if gold['intent'] != prediction['intent']:
        return 'intent_confusion'
    if spans['partial']:
        return 'entity_boundary_or_fragmentation'
    if spans['wrong_label']:
        return 'wrong_entity_label'
    if spans['missing']:
        return 'missing_entity_detail'
    if spans['extra']:
        return 'extra_context_entity'
    return None


def sha(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump_rows(path: Path, rows: list[dict]) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n' for row in rows), encoding='utf-8')


def main() -> None:
    import torch
    from evaluation import evaluate
    from predict import SaarthiMuRIL
    torch.set_num_threads(6)
    output = ROOT/'reports/v4_audit'
    output.mkdir(exist_ok=True, parents=True)
    refs_path = ROOT/'model_v2/release_references.jsonl'
    saved_path = ROOT/'model_v3/tuned_release_predictions.jsonl'
    checkpoint = ROOT/'model_v3/tuned.safetensors'
    for path in (checkpoint, refs_path):
        if not path.is_file():
            raise FileNotFoundError(f'Missing required file before training: {path}')
    references = read_rows(refs_path)
    if len(references) != 100:
        raise ValueError(f'Expected 100 references, found {len(references)}')
    indexed(references)
    saved = read_rows(saved_path) if saved_path.is_file() else None
    if saved is not None:
        join_by_id(references, saved)
    by_text = {row['text']: row for row in references}
    if len(by_text) != len(references):
        raise ValueError('Cannot uniquely bind regenerated outputs by text')
    reader = SaarthiMuRIL(ROOT/'model_v3')
    outputs = reader.predict_many([row['text'] for row in references])
    regenerated = []
    for prediction in outputs:
        text = prediction['text']
        if text not in by_text:
            raise ValueError('Prediction returned an unexpected command text')
        regenerated.append({'id': by_text[text]['id'], **prediction})
    pairs = join_by_id(references, regenerated)
    regenerated = [prediction for _, prediction in pairs]
    dump_rows(output/'v3_regenerated_text_bound_predictions.jsonl', regenerated)
    saved_changes = []
    score_max_difference = 0.
    if saved is not None:
        old_map = indexed(saved)
        for prediction in regenerated:
            old = old_map[prediction['id']]
            if old['intent'] != prediction['intent'] or {signature(e) for e in old['entities']} != {signature(e) for e in prediction['entities']}:
                saved_changes.append(prediction['id'])
            score_max_difference = max(score_max_difference, abs(old['intent_score']-prediction['intent_score']))
    saved_without_text = sum('text' not in row for row in saved) if saved is not None else 0
    identity_note = ('No saved predictions were available; all predictions were generated from the actual checkpoint.' if saved is None else
                     f'{saved_without_text} saved predictions omit text; ID and entity substring checks cannot prove full command agreement for those rows. All 100 outputs were regenerated and joined to reference IDs using exact output text.')
    metrics = evaluate([gold for gold, _ in pairs], regenerated)
    rows = []
    counts = Counter()
    event_counts = Counter()
    full = []
    for gold, prediction in pairs:
        detail = compare_spans(gold['entities'], prediction['entities'])
        cause = primary_cause(gold, prediction, detail)
        record = {'id': gold['id'], 'command': gold['text'], 'language': gold['language'],
                  'expected_intent': gold['intent'], 'predicted_intent': prediction['intent'],
                  'intent_score': prediction['intent_score'], 'expected_entities': gold['entities'],
                  'predicted_entities': prediction['entities'], 'primary_cause': cause or 'fully_correct',
                  'missing_spans': detail['missing'], 'extra_spans': detail['extra'],
                  'partially_matched_spans': detail['partial'], 'wrongly_labelled_spans': detail['wrong_label'],
                  'reference_review_flag': bool(REVIEW_NOTES.get(gold['id'])),
                  'reference_review_reason': REVIEW_NOTES.get(gold['id'], '')}
        full.append(record)
        if cause:
            rows.append(record)
            counts[cause] += 1
            event_counts.update({name: len(detail[name]) for name in ('missing','extra','partial','wrong_label')})
    assert sum(counts.values()) == len(rows)
    if round(metrics['joint_exact_accuracy']*100) != 100-len(rows):
        raise ValueError('Failure categories do not agree with scorer')
    for filename, records in [('v3_failures.csv', rows), ('v3_all_commands.csv', full)]:
        with (output/filename).open('w', newline='', encoding='utf-8-sig') as stream:
            writer=csv.DictWriter(stream, fieldnames=list(full[0])); writer.writeheader()
            for row in records:
                writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list,dict)) else v for k,v in row.items()})
    summary = {'checkpoint':str(checkpoint.relative_to(ROOT)), 'checkpoint_sha256':sha(checkpoint),
               'references':str(refs_path.relative_to(ROOT)), 'references_sha256':sha(refs_path),
               'saved_predictions':str(saved_path.relative_to(ROOT)),
               'saved_predictions_sha256':sha(saved_path) if saved_path.exists() else None,
               'reference_rows':len(references), 'saved_rows':len(saved) if saved is not None else 0,
               'saved_predictions_without_text':saved_without_text if saved is not None else None,
               'text_identity_note':identity_note,
               'regenerated_rows_with_exact_text_agreement':len(pairs), 'saved_intent_or_span_changes':saved_changes,
               'max_intent_score_difference':score_max_difference,
               'fully_correct':100-len(rows), 'failed_commands':len(rows),'reproduces_72_of_100':100-len(rows)==72,
               'primary_cause_priority':['intent_confusion','entity_boundary_or_fragmentation','wrong_entity_label','missing_entity_detail','extra_context_entity'],
               'primary_cause_counts':dict(counts.most_common()),'top_three':counts.most_common(3),
               'span_error_events':dict(event_counts),'reference_review_flags':REVIEW_NOTES,'metrics':metrics,
               'references_changed':False}
    (output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    (output/'all_command_details.json').write_text(json.dumps(full,ensure_ascii=False,indent=2)+'\n')
    notes=['# V3 regression audit for v4','',f'Actual v3 checkpoint: `{summary["checkpoint_sha256"]}`.','',
           identity_note + (f' Saved intent/span changes: {len(saved_changes)}.' if saved is not None else ''),
           '',f'**Fully correct: {100-len(rows)}/100. Failures: {len(rows)}.**','',
           '| Primary cause | Commands |','|---|---:|']
    notes += [f'| {cause} | {count} |' for cause,count in counts.most_common()]
    notes += ['', 'One primary cause is assigned per failed command using the documented priority. Span-level secondary errors remain in the CSV. Partial matches are diagnostic only; the official score remains exact start/end/label matching.', '', '## Top three representative examples']
    for cause,_ in counts.most_common(3):
        for row in [r for r in rows if r['primary_cause']==cause][:2]:
            notes += ['',f'### {cause}: {row["id"]}',row['command'],
                      f'Intent: {row["expected_intent"]} → {row["predicted_intent"]}',
                      'Expected: '+json.dumps(row['expected_entities'],ensure_ascii=False),
                      'Predicted: '+json.dumps(row['predicted_entities'],ensure_ascii=False)]
    notes += ['', '## Questionable reference policies for human review',
              'Flags identify possible annotation-policy ambiguity, not proof the reference is wrong. No labels were changed.']
    notes += ['', '\n'.join(f'- `{key}`: {value}' for key,value in REVIEW_NOTES.items())]
    (output/'audit_report.md').write_text('\n'.join(notes)+'\n')
    public=ROOT.parents[1]/'outputs'
    import shutil
    shutil.copyfile(output/'v3_failures.csv', public/'v4_failure_audit.csv')
    shutil.copyfile(output/'audit_report.md', public/'v3_audit_for_v4.md')
    print(json.dumps({k:summary[k] for k in ['fully_correct','failed_commands','reproduces_72_of_100','top_three','span_error_events','saved_intent_or_span_changes','max_intent_score_difference']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
