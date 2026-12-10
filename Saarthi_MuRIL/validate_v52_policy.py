"""Compare temporal-recovery policy on v5.1 validation cache, never on test predictions."""
import json
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer
from generate_data import ROOT, read_rows
from train import encode, REVISION
from predict_v52 import apply_v52_raw
from medicine_resolver import MedicineResolver
from compare_v3_v4 import bind_outputs
from evaluate_v5 import score_v5, sha


def main():
    torch.set_num_threads(6)
    rows=read_rows(ROOT/'data_v51/validation.jsonl')
    cache=ROOT/'reports/v51_validation/raw.safetensors'
    # This raw cache was saved by the actual selected v5.1 validation audit.
    tensors=load_file(cache)
    tokenizer=AutoTokenizer.from_pretrained('google/muril-base-cased',revision=REVISION,use_fast=True)
    features=encode(tokenizer,rows,128)
    raw=[{key:tensors[f'{i}_{key}'] for key in ('intent_logits','emissions','roles','verification_emissions')} for i in range(len(rows))]
    resolver=MedicineResolver();results=[]
    for recover in (False,True):
        preds=bind_outputs(rows,[apply_v52_raw(r,f,{'intent':1.,'token':1.,'verification':1.},{'recover_temporal':recover},resolver) for r,f in zip(raw,features,strict=True)])
        m=score_v5(rows,preds)
        score=.45*m['entity']['f1']+.3*m['intent']['macro_f1']+.25*m['joint_accuracy']
        results.append({'recover_temporal':recover,'release_eligible':not recover,'score':score,'metrics':m})
    selected=max((r for r in results if r['release_eligible']),key=lambda r:r['score'])
    report={'selected_recover_temporal':selected['recover_temporal'],'fit_split':'v51_validation_only',
            'holdout_used':False,'selection_constraint':'Temporal injection is ineligible: it can add negated/distractor dates. The true branch is an ablation only.','validation_sha256':sha(ROOT/'data_v51/validation.jsonl'),
            'source_checkpoint_sha256':sha(ROOT/'model_v51/tuned.safetensors'),'raw_cache_sha256':sha(cache),'policy_source_sha256':{p:sha(ROOT/p) for p in ('safety_router_v52.py','intent_policy_v52.py','entity_refiner_v52.py','predict_v52.py')},'candidates':results}
    (ROOT/'reports/v52_policy_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps([{'recover_temporal':r['recover_temporal'],'intent_f1':r['metrics']['intent']['macro_f1'],'entity_f1':r['metrics']['entity']['f1'],'joint':r['metrics']['joint_correct'],'sos_misses':r['metrics']['sos']['misses']} for r in results],indent=2))

if __name__=='__main__':main()
