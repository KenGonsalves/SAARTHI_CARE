"""Evaluate frozen candidate B on five regressions and a second new holdout."""
import argparse
import gc
import json
from pathlib import Path
from compare_v3_v4 import bind_outputs, write_failures
from compare_v52 import per_language, fraction
from evaluate_v5 import sha, score_v5 as legacy_score
from evaluate_v51 import provenance as v51_provenance
from evaluate_v52 import DATASETS as PREVIOUS, score_v5, metric_failures
from generate_data import ROOT, read_rows
from v52_release_evidence import verify_candidate_b, FREEZE

DATASETS = {**{('v52_previous_400' if k=='v52_untouched' else k):v for k,v in PREVIOUS.items()},
            'v52_final_untouched_200':'data_v52_confirmation/fresh_holdout.jsonl'}


def dump(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def verify_release(path):
    failures=[]
    try:
        path=Path(path).resolve()
        report=json.loads(Path(path).read_text())
        if report['candidate']!='5.2-B' or set(report['datasets'])!=set(DATASETS):
            raise ValueError('Incomplete candidate-B benchmark set')
        if report['evidence']!=verify_candidate_b() or report['freeze_sha256']!=sha(FREEZE):
            raise ValueError('Stale candidate-B evidence')
        for name,relative in DATASETS.items():
            item=report['datasets'][name];pred=(path.parent/item['predictions']).resolve()
            if not pred.is_relative_to(path.parent):raise ValueError('Prediction path outside report folder')
            if item['reference']!=relative or sha(ROOT/relative)!=item['reference_sha256'] or sha(pred)!=item['predictions_sha256']:
                raise ValueError(f'Evidence hash mismatch: {name}')
            rows=read_rows(ROOT/relative);outputs=read_rows(pred)
            if any(p.get('pipeline_candidate')!='5.2-B' for p in outputs):
                raise ValueError('Missing candidate-B prediction marker')
            metrics=score_v5(rows,outputs)
            if metrics!=item['metrics'] or per_language(rows,outputs,score_v5)!=item['by_language']:
                raise ValueError(f'Saved score mismatch: {name}')
            failures.extend(metric_failures(name,metrics))
    except (OSError,ValueError,KeyError,TypeError,RuntimeError) as error:
        failures.append(f'Invalid/missing evidence: {error}')
    return {'passed':not failures,'failures':failures,'production_ready_claim':False,
            'policy':'Unchanged strict v5.2 gates: zero hybrid/normal-flow SOS misses, zero wrong/unexpected medicine and immediate hard-negative FPs; intent >=.85, entity >.90 on every set',
            'scope':'Synthetic text only; all proposals require applicable confirmation and execute nothing'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'reports/v52_release')
    parser.add_argument('--verify-only',type=Path)
    args=parser.parse_args()
    if args.verify_only:
        result=verify_release(args.verify_only);print(json.dumps(result,indent=2))
        raise SystemExit(0 if result['passed'] else 1)
    import torch
    from predict_v52_release import SaarthiMuRILV52Release
    from predict_v51 import SaarthiMuRILV51
    torch.set_num_threads(6)
    evidence=verify_candidate_b()
    args.output.mkdir(parents=True,exist_ok=True)
    for folder in ('predictions','failures'):(args.output/folder).mkdir(exist_ok=True)
    reader=SaarthiMuRILV52Release(ROOT/'model_v52')
    report={'candidate':'5.2-B','evidence':evidence,'freeze_sha256':sha(FREEZE),'datasets':{}}
    for name,relative in DATASETS.items():
        rows=read_rows(ROOT/relative)
        outputs=bind_outputs(rows,reader.predict_many([r['text'] for r in rows]))
        pred=args.output/f'predictions/{name}.jsonl'
        pred.write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in outputs))
        write_failures(args.output/f'failures/{name}.csv',rows,outputs,regression=name=='regression_100')
        m=score_v5(rows,outputs)
        report['datasets'][name]={'reference':relative,'reference_sha256':sha(ROOT/relative),
             'predictions':str(pred.relative_to(args.output)),'predictions_sha256':sha(pred),
             'metrics':m,'by_language':per_language(rows,outputs,score_v5)}
        print(json.dumps({'dataset':name,'intent':m['intent']['macro_f1'],'entity':m['entity']['f1'],
                         'sos':m['sos']['misses'],'routing':m['routing']['normal_flow_sos_misses'],
                         'fp':m['routing']['immediate_hard_negative_false_positives']},ensure_ascii=False),flush=True)
    if evidence!=verify_candidate_b():raise ValueError('Candidate B changed during evaluation')
    path=args.output/'evaluation.json';dump(path,report)
    gate=verify_release(path);dump(args.output/'release_gate.json',gate)
    del reader;gc.collect()
    baseline_proof=v51_provenance(ROOT/'model_v51')
    reader=SaarthiMuRILV51(ROOT/'model_v51')
    rows=read_rows(ROOT/DATASETS['v52_final_untouched_200'])
    outputs=bind_outputs(rows,reader.predict_many([r['text'] for r in rows]))
    pred=args.output/'predictions/v51_final_untouched_200.jsonl'
    pred.write_text(''.join(json.dumps(p,ensure_ascii=False,allow_nan=False)+'\n' for p in outputs))
    write_failures(args.output/'failures/v51_final_untouched_200.csv',rows,outputs,regression=False)
    if baseline_proof!=v51_provenance(ROOT/'model_v51'):raise ValueError('Baseline changed')
    baseline={'evidence':baseline_proof,'reference':DATASETS['v52_final_untouched_200'],
              'reference_sha256':sha(ROOT/DATASETS['v52_final_untouched_200']),
              'predictions':str(pred.relative_to(args.output)),'predictions_sha256':sha(pred),
              'metrics':legacy_score(rows,outputs),'by_language':per_language(rows,outputs)}
    dump(args.output/'v51_fresh_baseline.json',baseline)
    print(json.dumps({'gate':gate,'v51_fresh_metrics':baseline['metrics']},ensure_ascii=False),flush=True)
    raise SystemExit(0 if gate['passed'] else 1)


if __name__=='__main__':main()
