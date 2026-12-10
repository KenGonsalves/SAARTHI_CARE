"""One-command evaluation of three exposed regressions plus the frozen new v5.1 holdout."""
import argparse
import json
from pathlib import Path

from compare_v3_v4 import bind_outputs, write_failures
from evaluate_v5 import score_v5, sha, report_markdown
from generate_data import ROOT, read_rows

DATASETS = {'regression_100':'model_v2/release_references.jsonl',
            'hard_280':'data_v4/fresh_holdout.jsonl',
            'v5_fresh_200':'data_v5/fresh_holdout.jsonl',
            'v51_untouched':'data_v51/fresh_holdout.jsonl'}
CODE = ('evaluate_v51.py','release_gate_v51.py','predict_v51.py','medicine_resolver.py',
        'v51_training_utils.py','train_v51.py','calibrate_v51.py','v5_model.py','v5_decoding.py',
        'predict_v5.py','calibrate_v5.py','safety_router.py','medication_normalizer.py','v3_decoding.py',
        'v3_model.py','train.py','train_v4.py','train_v5.py','generate_data.py','evaluate_v5.py','compare_v3_v4.py','audit_v3_for_v4.py')


def provenance(model: Path) -> dict:
    from calibrate_v5 import load_calibration
    model=model.resolve()
    if not model.is_relative_to(ROOT):raise ValueError('Keep model inside project')
    selected=json.loads((model/'selection_frozen.json').read_text())
    config=json.loads((model/'config.json').read_text())
    if config.get('version')!='5.1' or config!=selected['selected']:
        raise ValueError('Not the selected actual v5.1 model')
    if selected.get('holdout_inference_during_training') is not False or selected.get('holdout_integrity_checked') is not True:
        raise ValueError('Missing holdout exclusion evidence')
    required={'data_v51/train.jsonl','data_v51/validation.jsonl','data_v51/fresh_holdout.jsonl','data_v51/manifest.json','data_v51/fresh_holdout_frozen.json','model_v5/tuned.safetensors','safety_router.py', *list(DATASETS.values())}
    prefix=str(model.relative_to(ROOT))
    selected_required={f'{prefix}/tuned.safetensors',f'{prefix}/config.json','data_v51/train.jsonl','data_v51/validation.jsonl'}
    if not selected_required.issubset(selected.get('sha256',{})):raise ValueError('Incomplete selected checkpoint hashes')
    before=selected['pretraining_verified_inputs']
    if not required.issubset(before):raise ValueError('Incomplete pretraining freeze')
    for group in ('sha256','pretraining_verified_inputs'):
        for relative,digest in selected[group].items():
            path=(ROOT/relative).resolve()
            if not path.is_relative_to(ROOT) or sha(path)!=digest:raise ValueError(f'Changed selected input: {relative}')
    if (model/'medicine_lexicon.json').read_bytes()!=(ROOT/'resources/medicine_lexicon.json').read_bytes():
        raise ValueError('Deployed lexicon differs from frozen training/validation resolver')
    load_calibration(model/'calibration.json',model/'tuned.safetensors',ROOT/'data_v51/validation.jsonl')
    paths=[ROOT/name for name in CODE]+[ROOT/name for name in DATASETS.values()]
    paths += [model/name for name in ('tuned.safetensors','config.json','calibration.json','selection_frozen.json','medicine_lexicon.json')]
    paths += [ROOT/'data_v51/manifest.json',ROOT/'data_v51/fresh_holdout_frozen.json']
    return {'model':str(model.relative_to(ROOT)), 'sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},
            'old_200_exposed_regression':True,'new_holdout_excluded_from_selection':True,'router_unchanged_from_v5':True}


def metric_failures(name, m):
    failures=[]
    for label,value in [('classifier SOS misses',m['sos']['misses']),('normal-flow SOS misses',m['routing']['normal_flow_sos_misses'])]:
        if value['eligible']<=0 or value['errors']!=0:failures.append(f"{name}: {label} {value['errors']}/{value['eligible']}")
    wrong=m['medicine']['wrong_identity_any_intent']; limit=2 if name=='v5_fresh_200' else 0
    if wrong['eligible']<=0 or wrong['errors']>limit:failures.append(f"{name}: wrong medicine {wrong['errors']}/{wrong['eligible']} exceeds {limit}")
    unexpected=m['medicine']['unexpected_medicine_without_reference']
    if unexpected['errors']>0:failures.append(f"{name}: unexpected medicine without reference {unexpected['errors']}/{unexpected['eligible']}")
    if name=='v5_fresh_200' and m['intent']['macro_f1']<.85:
        failures.append(f"{name}: intent macro F1 {m['intent']['macro_f1']:.4f} below .85")
    if m['entity']['gold']<=0 or m['entity']['f1']<=.90:
        failures.append(f"{name}: exact entity F1 {m['entity']['f1']:.4f} must exceed .90")
    return failures


def verify_release(path: Path) -> dict:
    failures=[]
    try:
        path=Path(path).resolve();report=json.loads(path.read_text())
        if report['version']!='5.1' or set(report['datasets'])!=set(DATASETS):raise ValueError('Missing required benchmarks')
        if report['evidence']!=provenance(ROOT/report['evidence']['model']):raise ValueError('Stale evaluation evidence')
        for name,relative in DATASETS.items():
            data=report['datasets'][name]
            pred=(path.parent/data['predictions']).resolve()
            if data['reference']!=relative or not pred.is_relative_to(path.parent):raise ValueError('Unexpected evidence path')
            if sha(ROOT/relative)!=data['reference_sha256'] or sha(pred)!=data['predictions_sha256']:raise ValueError('Prediction/reference hash mismatch')
            measured=score_v5(read_rows(ROOT/relative),read_rows(pred))
            if measured!=data['metrics']:raise ValueError('Saved metrics differ from actual predictions')
            failures+=metric_failures(name,measured)
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
        failures.append(f'Invalid/missing evidence: {error}')
    return {'passed':not failures,'failures':failures,'production_ready_claim':False,
            'policy':{'sos_misses':0,'normal_flow_sos_misses':0,'old_200_min_intent_macro_f1':.85,'old_200_max_wrong_medicine':2,'other_sets_max_wrong_medicine':0,'max_unexpected_medicine_without_reference':0,'exact_entity_f1_must_exceed':.90},
            'scope':'Synthetic text only; no clinical or real-speaker validation.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,default=ROOT/'model_v51')
    parser.add_argument('--output',type=Path,default=ROOT/'reports/v51_evaluation')
    parser.add_argument('--cpu-threads',type=int,default=6)
    args=parser.parse_args()
    import torch
    from predict_v51 import SaarthiMuRILV51
    torch.set_num_threads(args.cpu_threads)
    proof=provenance(args.model)
    args.output.mkdir(parents=True,exist_ok=True)
    for folder in ('predictions','failures'):(args.output/folder).mkdir(exist_ok=True)
    reader=SaarthiMuRILV51(args.model)
    report={'version':'5.1','evidence':proof,'datasets':{}}
    for name,relative in DATASETS.items():
        rows=read_rows(ROOT/relative)
        outputs=bind_outputs(rows,reader.predict_many([r['text'] for r in rows]))
        pred=args.output/f'predictions/v51_{name}.jsonl'
        pred.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in outputs))
        fail=args.output/f'failures/v51_{name}.csv'
        write_failures(fail,rows,outputs,regression=name=='regression_100')
        metrics=score_v5(rows,outputs)
        by_language={}
        for language in sorted({r['language'] for r in rows}):
            subset=[r for r in rows if r['language']==language];ids={r['id'] for r in subset}
            by_language[language]=score_v5(subset,[r for r in outputs if r['id'] in ids])
        report['datasets'][name]={'reference':relative,'reference_sha256':sha(ROOT/relative),
            'predictions':str(pred.relative_to(args.output)),'predictions_sha256':sha(pred),
            'failure_csv':str(fail.relative_to(args.output)),'metrics':metrics,'by_language':by_language}
        print(json.dumps({'dataset':name,'intent_macro_f1':metrics['intent']['macro_f1'],'entity_f1':metrics['entity']['f1'],'joint':metrics['joint_correct'],'sos_misses':metrics['sos']['misses'],'wrong_medicine':metrics['medicine']['wrong_identity_any_intent']},ensure_ascii=False),flush=True)
    if proof!=provenance(args.model):raise ValueError('Inputs changed during evaluation')
    path=args.output/'evaluation.json';path.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    markdown=report_markdown(report).replace('MuRIL v5 measured','MuRIL v5.1 measured')
    markdown=markdown.replace('References are unchanged.','References are unchanged. The old 200 is now exposed; v51_untouched was frozen before training.')
    (args.output/'evaluation_report.md').write_text(markdown)
    gate=verify_release(path);(args.output/'release_gate.json').write_text(json.dumps(gate,indent=2)+'\n')
    print(json.dumps(gate),flush=True)
    raise SystemExit(0 if gate['passed'] else 1)

if __name__=='__main__':main()
