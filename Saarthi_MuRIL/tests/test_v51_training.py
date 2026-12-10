from copy import deepcopy
import torch
from build_v5_data import validate_rows
from generate_data import INTENTS
from v51_training_utils import lexical_variant, class_sample, set_dropout, annotate_all_targets


def row():
    text='For Mimora 10 mg, use BD; leave Tenvil.'
    def span(value,label,**extra):
        a=text.index(value);return {'text':value,'start':a,'end':a+len(value),'label':label,**extra}
    return {'id':'x','text':text,'intent':'MEDICATION_LOOKUP','entities':[span('Mimora 10 mg','MEDICINE')],
            'candidate_medicines':[span('Mimora 10 mg','MEDICINE',target=True),span('Tenvil','MEDICINE',target=False)],
            'verification_entities':[span('10 mg','DOSAGE'),span('BD','FREQUENCY')]}


def test_augmentation_offsets_and_source_immutability():
    original=row();snapshot=deepcopy(original)
    for mode in ['mask','swap']:
        changed=lexical_variant(original,mode,42)
        validate_rows([changed])
        assert changed['entities'][0]['text']!='Mimora 10 mg'
        assert changed['verification_entities'][0]['text']=='BD'
        assert changed['candidate_medicines'][1]['target'] is False
    assert original==snapshot


def test_no_medicine_not_augmented():
    assert lexical_variant({'id':'x','text':'hi','entities':[]},'mask',1) is None


def test_inverse_sqrt_sampling_and_reproducibility():
    features=[{'intent':0} for _ in range(900)]+[{'intent':1} for _ in range(100)]
    sample=class_sample(features,42)
    minority=sum(f['intent']==1 for f in sample)
    assert 180<minority<320
    assert sample==class_sample(features,42)


def test_dropout_applied_to_nested_modules():
    model=torch.nn.Sequential(torch.nn.Dropout(.1),torch.nn.Sequential(torch.nn.Dropout(.1)))
    set_dropout(model,.2)
    assert all(m.p==.2 for m in model.modules() if isinstance(m,torch.nn.Dropout))


def test_lookup_target_supervision():
    value=row();text=value['text']
    offsets=[(i,i+1) for i in range(len(text))]
    item={'row':value,'offsets':offsets,'word_ids':list(range(len(text))),'tags':torch.zeros(len(text),dtype=torch.long)}
    annotate_all_targets([item])
    first,second=value['candidate_medicines']
    assert item['roles'][first['start']:first['end']].eq(1).all()
    assert item['role_weights'][second['start']:second['end']].gt(0).all()
