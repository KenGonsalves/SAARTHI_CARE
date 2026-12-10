"""Training-only lexical augmentation and all-intent target supervision."""
from collections import Counter
from copy import deepcopy
import random
import torch
from torch import nn
from train_v4 import annotate_features


def set_dropout(model, probability=.2):
    if not 0 <= probability < 1:raise ValueError('Invalid dropout')
    for module in model.modules():
        if isinstance(module, nn.Dropout):module.p=probability
        if hasattr(module,'dropout_prob'):module.dropout_prob=probability


def annotate_all_targets(features):
    annotate_features(features)
    for item in features:
        if item['row']['intent'] not in ('MEDICATION_LOOKUP','CLARIFY'):continue
        for entity in item['row'].get('candidate_medicines',[]):
            positions=[i for i,(a,b) in enumerate(item['offsets']) if b>a and a<entity['end'] and b>entity['start']]
            if not positions or item['offsets'][positions[0]][0]!=entity['start'] or item['offsets'][positions[-1]][1]!=entity['end']:
                raise ValueError('Target span does not align')
            for position in positions:
                item['roles'][position]=float(entity['target']);item['role_weights'][position]=1/len(positions)


def lexical_variant(row, mode, seed):
    """Replace candidate spans while updating every downstream offset, including auxiliary spans."""
    if mode not in ('mask','swap'):raise ValueError('Unknown lexical augmentation')
    result=deepcopy(row);rng=random.Random(seed)
    spans={(e['start'],e['end']) for e in row['entities'] if e['label']=='MEDICINE'}
    spans.update((e['start'],e['end']) for e in row.get('candidate_medicines',[]))
    ordered=sorted(spans)
    if any(b>c for (_,b),(c,_) in zip(ordered,ordered[1:])):return None
    if any(e['label']!='MEDICINE' and a<e['end'] and b>e['start'] for a,b in ordered for e in row['entities']):return None
    if not ordered:return None
    for k,(a,b) in enumerate(reversed(ordered)):
        replacement=f'[DRUG_{seed:X}_{k}]' if mode=='mask' else 'Zyx'+''.join(rng.choice('bcdfghklmnprstvwz')+rng.choice('aeiou') for _ in range(4))
        delta=len(replacement)-(b-a)
        result['text']=result['text'][:a]+replacement+result['text'][b:]
        for field in ('entities','candidate_medicines','verification_entities'):
            revised=[]
            for entity in result.get(field,[]):
                start,end=entity['start'],entity['end']
                if start==a and end==b:
                    entity['end']=a+len(replacement);entity['text']=replacement
                elif start>=b:
                    entity['start']+=delta;entity['end']+=delta
                elif start<b and end>a:
                    if field=='verification_entities':continue
                    raise ValueError('Unexpected augmentation overlap')
                entity['text']=result['text'][entity['start']:entity['end']]
                revised.append(entity)
            if field in result:result[field]=revised
    result['id']+=f'/augment/{mode}/{seed}'
    result['augmentation']=mode
    return result


def class_sample(features, seed):
    counts=Counter(f['intent'] for f in features)
    weights=torch.tensor([counts[f['intent']]**-.5 for f in features],dtype=torch.double)
    generator=torch.Generator().manual_seed(seed)
    indices=torch.multinomial(weights,len(features),replacement=True,generator=generator).tolist()
    return [features[i] for i in indices]
