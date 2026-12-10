"""Compare v4 fine-tuning schedules with fixed v3 decoding policy using validation only.

This module never reads test, challenge, novel_test, or release reference/prediction
rows. Final evaluation lives in compare_v3_v4.py and runs after selection is frozen.
"""
import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoTokenizer

from evaluation import evaluate
from generate_data import BIO, INTENTS, ROOT, read_rows, write_rows
from train import REVISION, batches, encode, mask_for, pack
from v3_model import JointMuRILV3, apply_policy, collect_raw, restore_v3, save_v3

TRIALS = (
    {'name':'gentle','encoder_lr':3e-6,'epochs':4,'token_weight':1.8,'frequency_power':0.20,'role_weight':0.6},
    {'name':'targeted','encoder_lr':7e-6,'epochs':6,'token_weight':2.0,'frequency_power':0.15,'role_weight':0.6},
)


def filter_role_conflicts(features: list[dict]) -> list[dict]:
    """Ignore contradictory legacy auxiliary labels without editing saved rows."""
    ignored=[]
    for item in features:
        row=item['row']; kept=[]
        for candidate in row.get('candidate_medicines',[]):
            conflicts=[entity for entity in row['entities']
                       if entity['start']<candidate['end'] and entity['end']>candidate['start']
                       and (entity['label']!='MEDICINE' or not candidate['target'])]
            if conflicts:
                ignored.append({'id':row['id'],'candidate':candidate,'conflicting_gold':conflicts})
            else:kept.append(candidate)
        item['row']=dict(row,candidate_medicines=kept)
    return ignored



def annotate_features(features: list[dict]) -> None:
    for item in features:
        offsets=item['offsets']; size=len(offsets)
        role=torch.zeros(size); role_weight=torch.zeros(size)
        if item['row']['intent'] in ('MEDICATION_TAKEN','MEDICATION_SKIP','MEDICATION_SNOOZE'):
            for candidate in item['row'].get('candidate_medicines',[]):
                positions=[i for i,(a,b) in enumerate(offsets) if b>a and a<candidate['end'] and b>candidate['start']]
                if not positions:raise ValueError('Empty medicine candidate alignment')
                if offsets[positions[0]][0]!=candidate['start'] or offsets[positions[-1]][1]!=candidate['end']:
                    raise ValueError(f"Candidate cannot align: {candidate}")
                for position in positions:role[position]=float(candidate['target']);role_weight[position]=1/len(positions)
        item['roles']=role;item['role_weights']=role_weight
        counts=Counter(w for w,t in zip(item['word_ids'],item['tags'],strict=True) if int(t)>=0)
        weights=[]
        for i,(word,tag) in enumerate(zip(item['word_ids'],item['tags'].tolist(),strict=True)):
            if tag<0:weights.append(0.);continue
            boundary=tag>0 and (BIO[tag].startswith('B-') or i+1==size or int(item['tags'][i+1])!=tag+(tag%2))
            weights.append((1.5 if boundary else 1.)/counts[word])
        item['token_weights']=torch.tensor(weights)


@torch.no_grad()
def cache_prefix(model, features, pad_id, batch_size, device) -> None:
    model.eval()
    groups=batches(features,batch_size)
    for index,group in enumerate(groups,1):
        hidden=model.prefix(pack(group,'ids',pad_id,device),mask_for(group,device))
        for item,sequence in zip(group,hidden.cpu(),strict=True):item['prefix']=sequence[:len(item['ids'])].clone()
        if index%50==0 or index==len(groups):print(json.dumps({'phase':'cache','batches':index,'total':len(groups)}),flush=True)


def calibration(rows: list[dict], features: list[dict], raw: list[dict]) -> tuple[dict,dict,list[dict]]:
    candidates=[]
    best=None
    for threshold in (0.30,):
        for margin in (0.5,):
            predictions=[apply_policy(item,feature,threshold,margin) for item,feature in zip(raw,features,strict=True)]
            metrics=evaluate(rows,predictions)
            critical=metrics['critical_at_argmax']
            missed=critical['missed_sos']['failures']; false=critical['false_sos']['failures']
            med=critical['medication_response_error']['rate'] or 0.
            risk=(5*missed+false)/len(rows)
            score=0.25*metrics['macro_f1']+0.40*metrics['entity_f1']+0.25*metrics['joint_exact_accuracy']+0.10*(1-med)-0.5*risk
            result={'sos_threshold':threshold,'target_margin':margin,'selection_score':score,
                    'sos_misses':missed,'sos_false_positives':false,'weighted_sos_cost':5*missed+false,
                    'intent_macro_f1':metrics['macro_f1'],'entity_f1':metrics['entity_f1'],
                    'joint_exact_accuracy':metrics['joint_exact_accuracy'],'medication_error_rate':med}
            candidates.append(result)
            # Prefer a stricter target margin and SOS threshold if validation outcomes tie.
            key=(score,-risk,threshold,margin)
            if best is None or key>best[0]:best=(key,result,metrics)
    return best[1],best[2],candidates


def input_integrity(data: Path, checkpoint: Path) -> dict:
    """Require reserved holdout and immutable source copies before any optimization."""
    def digest(path):
        with path.open('rb') as stream:
            return hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest=json.loads((data/'manifest.json').read_text())
    if not (data/'fresh_holdout_frozen.json').is_file():
        raise FileNotFoundError('Reserve and freeze a fresh holdout before training.')
    checks={}
    for split in ('train','validation','fresh_holdout'):
        path=data/f'{split}.jsonl'
        actual=digest(path)
        expected=manifest['splits'][split]['sha256']
        if actual!=expected:raise ValueError(f'Dataset changed after preparation: {split}')
        checks[str(path.relative_to(ROOT))]=actual
    frozen_path=data/'fresh_holdout_frozen.json'
    frozen=json.loads(frozen_path.read_text())
    if frozen.get('sha256')!=digest(data/'fresh_holdout.jsonl'):
        raise ValueError('Fresh holdout differs from its independent pretraining freeze')
    if manifest.get('fresh_holdout_frozen')!=frozen:
        raise ValueError('Manifest and independent holdout freeze disagree')
    if manifest.get('fresh_holdout_frozen_sidecar_sha256')!=digest(frozen_path):
        raise ValueError('Fresh holdout freeze sidecar changed after preparation')
    for split in ('train','validation'):
        original=(ROOT/'data_v3'/f'{split}.jsonl').read_bytes()
        if not (data/f'{split}.jsonl').read_bytes().startswith(original):
            raise ValueError(f'Legacy {split} must be an unchanged prefix')
    previous=json.loads((ROOT/'model_v3/selection_frozen.json').read_text())
    expected=previous['sha256']['model_v3/tuned.safetensors']
    if digest(checkpoint)!=expected:raise ValueError('Actual v3 checkpoint differs from the frozen v3 selection')
    checks['model_v3/tuned.safetensors']=expected
    checks['data_v4/manifest.json']=digest(data/'manifest.json')
    checks['data_v4/fresh_holdout_frozen.json']=digest(data/'fresh_holdout_frozen.json')
    return checks


def train(args) -> None:
    torch.set_num_threads(args.cpu_threads);torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed);random.seed(args.seed)
    device=torch.device('cpu');start=time.monotonic()
    args.output.mkdir(parents=True,exist_ok=True)
    manifest_path=args.data/'manifest.json'
    if not manifest_path.is_file():raise FileNotFoundError('V4 data manifest is required before training.')
    if not args.warm_start.is_file():raise FileNotFoundError(args.warm_start)
    if args.warm_start.resolve()!= (ROOT/'model_v3/tuned.safetensors').resolve():
        raise ValueError('This run must warm-start the audited actual v3 checkpoint.')
    verified_inputs=input_integrity(args.data,args.warm_start)
    (args.output/'training_inputs.json').write_text(json.dumps(verified_inputs,indent=2)+'\n')
    tokenizer=AutoTokenizer.from_pretrained(args.base,revision=REVISION,use_fast=True)
    parts={split:read_rows(args.data/f'{split}.jsonl') for split in ('train','validation')}
    features={s:encode(tokenizer,rows,128) for s,rows in parts.items()}
    ignored=[]
    for value in features.values():
        ignored.extend(filter_role_conflicts(value));annotate_features(value)
    (args.output/'ignored_legacy_role_conflicts.json').write_text(json.dumps(ignored,ensure_ascii=False,indent=2)+'\n')
    model=JointMuRILV3(args.base);restore_v3(model,args.warm_start);model.freeze_prefix()
    cache_prefix(model,features['train']+features['validation'],tokenizer.pad_token_id,args.batch_size,device)
    history=[];best_score=-math.inf
    for trial in TRIALS:
        random.seed(args.seed);torch.manual_seed(args.seed)
        restore_v3(model,args.warm_start);model.freeze_prefix()
        optimizer=torch.optim.AdamW([
            {'params':model.encoder.encoder.layer[model.split_layer:].parameters(),'lr':trial['encoder_lr']},
            {'params':list(model.intent.parameters())+list(model.entity.parameters()),'lr':3e-5},
            {'params':model.target.parameters(),'lr':5e-5},
        ],weight_decay=0.01)
        steps=math.ceil(len(features['train'])/args.batch_size)*trial['epochs'];warmup=max(1,int(.1*steps))
        def lr_scale(step):
            if step<warmup:return (step+1)/warmup
            fraction=min(1.,(step-warmup)/max(1,steps-warmup))
            return .2+.8*(1+math.cos(math.pi*fraction))/2
        scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_scale)
        tags=Counter(t for f in features['train'] for t in f['tags'].tolist() if t>=0)
        class_weights=torch.tensor([(max(tags.values())/max(tags[t],1))**trial['frequency_power'] for t in range(len(BIO))])
        counts=Counter(f['intent'] for f in features['train'])
        intent_weights=torch.tensor([(max(counts.values())/counts[i])**.3 for i in range(len(INTENTS))])
        trial_best=-math.inf
        for epoch in range(1,trial['epochs']+1):
            model.eval();model.encoder.encoder.layer[model.split_layer:].train();model.dropout.train();model.target.train()
            totals=Counter();groups=batches(features['train'],args.batch_size,True)
            for batch_index,group in enumerate(groups,1):
                mask=mask_for(group,device);hidden=model.tail(pack(group,'prefix',0.,device),mask)
                intent_logits,entity_logits=model.heads(hidden,mask);roles=model.target_logits(hidden,mask)
                gold_intents=torch.tensor([f['intent'] for f in group]); gold_tags=pack(group,'tags',-100,device)
                token_weights=pack(group,'token_weights',0.,device)
                intent_loss=F.cross_entropy(intent_logits,gold_intents,weight=intent_weights)
                token_loss=(F.cross_entropy(entity_logits.transpose(1,2),gold_tags,weight=class_weights,reduction='none',ignore_index=-100)*token_weights).sum()/token_weights.sum().clamp_min(1)
                role_weights=pack(group,'role_weights',0.,device)
                role_loss=(F.binary_cross_entropy_with_logits(roles,pack(group,'roles',0.,device),reduction='none')*role_weights).sum()/role_weights.sum().clamp_min(1)
                loss=intent_loss+trial['token_weight']*token_loss+trial['role_weight']*role_loss
                optimizer.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.)
                optimizer.step();scheduler.step()
                for name,value in [('intent_loss',intent_loss),('token_loss',token_loss),('role_loss',role_loss)]:totals[name]+=float(value.detach())*len(group)
                if batch_index%100==0:print(json.dumps({'trial':trial['name'],'epoch':epoch,'batch':batch_index,'total_batches':len(groups)}),flush=True)
            raw=collect_raw(model,features['validation'],args.batch_size,tokenizer.pad_token_id,device)
            policy,metrics,grid=calibration(parts['validation'],features['validation'],raw)
            record={'trial':trial,'epoch':epoch,**policy,**{k:v/len(features['train']) for k,v in totals.items()},'elapsed_seconds':round(time.monotonic()-start,1)}
            history.append(record);print(json.dumps(record),flush=True)
            write_rows(args.output/'training_history.jsonl',history)
            (args.output/f"{trial['name']}_epoch_{epoch}_validation.json").write_text(json.dumps({'selected':policy,'policy_grid':grid,'metrics':metrics},indent=2)+'\n')
            if policy['selection_score']>trial_best:
                trial_best=policy['selection_score'];save_v3(model,args.output/f"{trial['name']}.safetensors")
            if policy['selection_score']>best_score:
                best_score=policy['selection_score'];save_v3(model,args.output/'tuned.safetensors')
                config={'version':3,'model_release':4,'architecture':'JointMuRILV3','base_model':'google/muril-base-cased','base_revision':REVISION,
                        'tail_layers':4,'max_length':128,'intents':list(INTENTS),'bio_labels':list(BIO),'deploy_default':'tuned.safetensors',
                        'sos_threshold':policy['sos_threshold'],'target_margin':policy['target_margin'],
                        'selected_trial':trial,'selected_epoch':epoch,'seed':args.seed,'batch_size':args.batch_size,
                        'selection_score':best_score,'selection_split':'validation_only','policy_comparison':'same fixed SOS .30 and target margin .5 as v3','sos_miss_cost':5,'sos_false_positive_cost':1,
                        'warm_start_sha256':hashlib.sha256(args.warm_start.read_bytes()).hexdigest(),
                        'preview_only':True,'confirmation_required':True,'torch_version':str(torch.__version__)}
                (args.output/'config.json').write_text(json.dumps(config,indent=2)+'\n')
                (args.output/'selected_validation.json').write_text(json.dumps(metrics,indent=2,ensure_ascii=False)+'\n')
    # Selection is frozen here, before any test evaluation is permitted.
    hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [args.output/'tuned.safetensors',args.output/'config.json',args.data/'train.jsonl',args.data/'validation.jsonl']}
    selection={'selected':json.loads((args.output/'config.json').read_text()),'trials':list(TRIALS),'sha256':hashes,
               'duration_seconds':round(time.monotonic()-start,1),'holdout_inference_during_training':False,'holdout_integrity_checked':True,'pretraining_verified_inputs':verified_inputs,
               'selection_formula':'.25 intent F1 + .40 entity F1 + .25 joint + .10 medicine accuracy - .5 * (5 SOS misses + SOS false positives) / validation rows',
               'candidate_policies':{'sos_thresholds':[.3],'target_margins':[.5]},'decoding_policy_fixed_to_v3':True}
    (args.output/'selection_frozen.json').write_text(json.dumps(selection,indent=2)+'\n')
    print(json.dumps({'phase':'training_complete','selection':selection}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',default='google/muril-base-cased')
    parser.add_argument('--data',type=Path,default=ROOT/'data_v4')
    parser.add_argument('--output',type=Path,default=ROOT/'model_v4')
    parser.add_argument('--warm-start',type=Path,default=ROOT/'model_v3/tuned.safetensors')
    parser.add_argument('--batch-size',type=int,default=32)
    parser.add_argument('--cpu-threads',type=int,default=6)
    parser.add_argument('--seed',type=int,default=419)
    train(parser.parse_args())
