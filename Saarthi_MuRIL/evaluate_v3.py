"""One final evaluation after checkpoint, training data and policy are frozen."""
import hashlib
import json
from pathlib import Path

import torch

from evaluation import evaluate
from generate_data import ROOT, read_rows, write_rows
from predict import SaarthiMuRIL
from train import decode_entities, encode
from v3_model import apply_policy, collect_raw


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def spans(row: dict) -> set:
    return {(e['start'],e['end'],e['label']) for e in row['entities']}


def summary(metrics: dict) -> dict:
    critical=metrics['critical_at_argmax']
    return {'intent_macro_f1':metrics['macro_f1'],'entity_f1':metrics['entity_f1'],
            'joint_correct':round(metrics['joint_exact_accuracy']*metrics['examples']),
            'medication_errors':critical['challenge_medication_response_error']['failures'],
            'medication_opportunities':critical['challenge_medication_response_error']['opportunities'],
            'sos_false_positives':critical['challenge_sos_false_activation']['failures'],
            'sos_negative_opportunities':critical['challenge_sos_false_activation']['opportunities'],
            'sos_misses':critical['challenge_sos_missed_activation']['failures'],
            'sos_positive_opportunities':critical['challenge_sos_missed_activation']['opportunities']}


def markdown_table(results: dict) -> str:
    rows=['| Metric | v1 | v2 | v3 |','|---|---:|---:|---:|']
    fields=[('Intent Macro F1','intent_macro_f1'),('Exact-Match Entity F1','entity_f1'),
            ('Intent + All Details Correct / 100','joint_correct'),('Difficult Medication Errors / 21','medication_errors'),
            ('SOS False Positives / 18','sos_false_positives'),('SOS Misses / 13','sos_misses')]
    for title,key in fields:
        values=[f"{results[v][key]*100:.1f}%" if key.endswith('f1') else str(results[v][key]) for v in ('v1','v2','v3')]
        rows.append('| '+title+' | '+' | '.join(values)+' |')
    return '\n'.join(rows)


def main() -> None:
    torch.set_num_threads(6)
    folder=ROOT/'reports';folder.mkdir(exist_ok=True)
    frozen=json.loads((ROOT/'model_v3/selection_frozen.json').read_text())
    for name,digest in frozen['sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Selected input changed after freezing: {name}')
    manifest=json.loads((ROOT/'data_v3/manifest.json').read_text())
    for name,digest in manifest['frozen_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError(f'Immutable original changed: {name}')
    novel_name = 'data_v3/novel_test.jsonl'
    novel_hash = manifest['splits']['novel_test']['sha256']
    if sha(ROOT / novel_name) != novel_hash:
        raise ValueError('Grouped novel test changed after generation')
    for split in ('test','challenge'):
        if (ROOT/'data_v2'/f'{split}.jsonl').read_bytes()!=(ROOT/'data_v3'/f'{split}.jsonl').read_bytes():
            raise ValueError(f'Copied holdout changed: {split}')
    code_files=['train_v3.py','v3_model.py','v3_decoding.py','predict.py','build_v3_data.py','v3_catalog.py','evaluate_v3.py']
    (folder/'final_evaluation_inputs.json').write_text(json.dumps({'selection':frozen,'code_sha256':{name:sha(ROOT/name) for name in code_files},'holdouts':manifest['frozen_sha256'] | {novel_name: novel_hash}},indent=2)+'\n')
    reader=SaarthiMuRIL(ROOT/'model_v3')
    all_metrics={};failure_rows={};ablations={}
    paths={'release':ROOT/'model_v2/release_references.jsonl','test':ROOT/'data_v3/test.jsonl',
           'challenge':ROOT/'data_v3/challenge.jsonl','novel_test':ROOT/'data_v3/novel_test.jsonl'}
    for split,path in paths.items():
        rows=read_rows(path);features=encode(reader.tokenizer,rows,128,labelled=False)
        raw=collect_raw(reader.model,features,32,reader.tokenizer.pad_token_id,reader.device)
        predictions=[apply_policy(r,f,reader.config['sos_threshold'],reader.config['target_margin']) for r,f in zip(raw,features,strict=True)]
        write_rows(ROOT/'model_v3'/f'tuned_{split}_predictions.jsonl',predictions)
        all_metrics[split]=evaluate(rows,predictions)
        failure_rows[split]=[{'reference':g,'prediction':p,'intent_error':g['intent']!=p['intent'],'entity_error':spans(g)!=spans(p)}
                             for g,p in zip(rows,predictions,strict=True) if g['intent']!=p['intent'] or spans(g)!=spans(p)]
        if split=='release':
            from generate_data import INTENTS
            unfiltered=[{'id':f['row']['id'],'intent':INTENTS[int(r['probabilities'].argmax())],
                         'entities':decode_entities(f['row']['text'],f['offsets'],f['word_ids'],r['emissions'])} for r,f in zip(raw,features,strict=True)]
            masked=[apply_policy(r,f,1.0,1000.0) for r,f in zip(raw,features,strict=True)]
            selected=[apply_policy(r,f,1.0,reader.config['target_margin']) for r,f in zip(raw,features,strict=True)]
            ablations={'raw_argmax_bio':evaluate(rows,unfiltered),'intent_slot_constraints':evaluate(rows,masked),
                       'plus_target_selection':evaluate(rows,selected),'plus_sos_policy':all_metrics[split]}
        print(json.dumps({'split':split,'rows':len(rows),'macro_f1':all_metrics[split]['macro_f1'],'entity_f1':all_metrics[split]['entity_f1'],'joint':all_metrics[split]['joint_exact_accuracy']}),flush=True)
    gold=read_rows(paths['release'])
    baselines={version:evaluate(gold,read_rows(ROOT/'model_v2'/f'{prefix}_release_predictions.jsonl'))
               for version,prefix in [('v1','previous_version'),('v2','tuned')]}
    comparison={v:summary(m) for v,m in (baselines|{'v3':all_metrics['release']}).items()}
    result={'comparison':comparison,'v1_v2_saved_baselines':baselines,'v3_splits':all_metrics,'v3_release_ablations':ablations,
            'selected_config':reader.config,'selection_frozen':frozen,
            'interpretation':'v1/v2 saved argmax predictions versus v3 deployed proposal policy; all are non-executing. Release audited before v3, so it is regression evidence.',
            'speaker_limitation':'No real-speaker generalization claim is possible from these synthetic corpora.'}
    (folder/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    (folder/'v3_failures.json').write_text(json.dumps(failure_rows,ensure_ascii=False,indent=2)+'\n')
    table=markdown_table(comparison);(folder/'comparison.md').write_text(table+'\n');print(table,flush=True)


if __name__=='__main__':
    main()
