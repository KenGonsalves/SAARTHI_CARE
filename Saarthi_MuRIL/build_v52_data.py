"""Freeze a new ten-intent holdout and extend copies of v5 with grouped open-vocabulary data."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from string import Formatter

from build_v4_data import canonical, legacy_enriched, quarantine
from build_v5_data import alignment_check, validate_rows, verify_isolation, payload, stats, STRENGTH
from generate_data import ROOT, INTENTS, LANGUAGES, read_rows
from v52_catalog import CATALOG

DATA = ROOT/'data_v52'
REPORT = ROOT/'reports/v52_data'
WELLNESS = {
 'train': [('sleepy after lunch','दोपहर के खाने के बाद नींद आ रही','दुपारच्या जेवणानंतर झोप येते','lunch ke baad neend aa rahi','jevan nantar jhop yete'),
           ('less worried than before','पहले से कम चिंतित','आधीपेक्षा कमी काळजी वाटते','pehle se kam worried','aadhipeksha kami worried'),
           ('slept poorly and feel tired','नींद कम हुई और थकान है','झोप कमी झाली आणि थकवा आहे','neend kam hui aur thakan hai','jhop kami jhali ani thakva aahe')],
 'validation': [('steadier after resting','आराम के बाद अधिक स्थिर','विश्रांतीनंतर अधिक स्थिर','rest ke baad steady','rest nantar steady'),
                ('not as exhausted as earlier','पहले जितना थका नहीं','आधीइतका थकलो नाही','pehle jitna exhausted nahi','aadhiitka exhausted nahi')],
 'fresh_holdout': [('rested but a little slow','आराम हुआ पर थोड़ा सुस्त','विश्रांती झाली पण थोडे सुस्त','rest hua par thoda slow','rest jhala pan thode slow'),
                   ('slept better and feel calm','अच्छी नींद हुई और शांत लग रहा','चांगली झोप झाली आणि शांत वाटते','achhi neend hui aur calm lag raha','changli jhop jhali ani calm vatate')],
}
FIELDS = {'M':'MEDICINE','DATE':'DATE','TIME':'TIME','DURATION':'DURATION','WELLNESS':'WELLNESS','CAREGIVER':'CAREGIVER','LOCATION':'LOCATION'}
AUX = {'ACTION':'ACTION','FREQUENCY':'FREQUENCY','FOOD':'FREQUENCY'}
RESERVED = ('model_v2/release_references.jsonl','data_v4/fresh_holdout.jsonl','data_v51/fresh_holdout.jsonl','data_v5/fresh_holdout.jsonl','data_v3/test.jsonl','data_v3/challenge.jsonl','data_v3/novel_test.jsonl','data_v2/test.jsonl')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def drug(split, number, native=False):
    consonants = ('b','d','f','k','l','m','n','p','r','s','t','v','z')
    native_consonants = ('ब','द','फ','क','ल','म','न','प','र','स','त','व','झ')
    values = native_consonants if native else consonants
    a=values[number%13]; b=values[(number//13)%13]; c=values[(number//169)%13]
    prefix = {'train':('Ruz','रुझ'),'validation':('Wiq','विक'),'fresh_holdout':('Kez','केझ')}[split][int(native)]
    suffix = ('मॉल','सिन','लॉल','प्रिल','स्टॅटिन','प्राझोल','मायसिन')[number%7] if native else ('mol','cin','lol','pril','statin','prazole','mycin')[number%7]
    return prefix+(a+'ा'+b+'ि'+c if native else a+'a'+b+'i'+c)+suffix


def values(split, language, n):
    col=LANGUAGES.index(language); native=language in ('hi','mr')
    suffix=(' 250 mg tablet',' XR capsule',' 5 ml syrup',' Forte',' 40mg tablet','')[n%6]
    first,second = drug(split,n*2,native)+suffix,drug(split,n*2+1,native)+suffix
    if n%2: first,second=second,first
    return {'M':first,'D':second,
            'DATE':('next Thursday','अगले गुरुवार','पुढच्या गुरुवारी','agle guruvaar','pudhchya guruvaree')[col],
            'TIME':('7 PM','शाम सात','संध्याकाळी सात','shaam saat','sandhyakali saat')[col],
            'DURATION':('twelve minutes','बारह मिनट','बारा मिनिटे','barah minute','bara minute')[col],
            'WELLNESS':WELLNESS[split][n % len(WELLNESS[split])][col],
            'CAREGIVER':('Anjali','अंजली','अंजली','Anjali','Anjali')[col],
            'LOCATION':('River Park','नदी पार्क','नदी उद्यान','River Park','River Park')[col],
            'FREQUENCY':('OD','BD','TDS','subah shaam')[n%4],
            'FOOD':('after food','खाने के बाद','जेवणानंतर','khane ke baad','jevan nantar')[col],
            'ACTION':(('stopped','बंद','बंद','band','band') if n%2 else ('doubled','दोगुनी','दुप्पट','double','double'))[col]}


def generate(split):
    rows=[]; number=0
    count={'train':24,'validation':6,'fresh_holdout':4}[split]
    prefixes={
        'train':('','Listen: ','One thing: ','Please note: '),
        'validation':('','I have a request. ','Here is my message. ','Can you listen? '),
        'fresh_holdout':('','Here is what I mean. ','Please listen carefully. ','For this request: ')}
    for intent in INTENTS:
        for fi, templates in enumerate(CATALOG[split][intent]):
            family=f'v52/{split}/{intent}/{fi}'
            for n in range(count):
                number+=1
                for language,template in zip(LANGUAGES,templates,strict=True):
                    # Prefix is deliberately recorded as code-mixing, not speaker independence.
                    text=prefixes[split][n%len(prefixes[split])]; entities=[];candidates=[];aux=[]
                    slots=values(split,language,number)
                    for literal,slot,_,_ in Formatter().parse(template):
                        text+=literal
                        if slot is None:continue
                        start=len(text);text+=slots[slot]
                        span={'start':start,'end':len(text),'text':slots[slot]}
                        if slot in FIELDS:entities.append({'label':FIELDS[slot],**span})
                        if slot in ('M','D'):candidates.append({'label':'MEDICINE',**span,'target':slot=='M'})
                        if slot=='M':
                            for match in STRENGTH.finditer(slots[slot]):aux.append({'label':'DOSAGE','start':start+match.start(),'end':start+match.end(),'text':match.group()})
                        if slot in AUX:aux.append({'label':AUX[slot],**span})
                    row={'id':f'{family}/{language}/{n:02d}','text':text,'language':language,'intent':intent,
                         'entities':entities,'candidate_medicines':candidates,'verification_entities':aux,
                         'wording_family':family,'template_group':family,'template_id':family,
                         'template_signature':canonical(''.join(literal+(FIELDS.get(slot,slot or '') if slot else '') for literal,slot,_,_ in Formatter().parse(template))),
                         'source':'v52_open_vocabulary','split':split,'speaker_provenance':'synthetic family; no recorded speaker'}
                    if intent=='SOS_REQUEST':row['critical_case']='sos_positive'
                    elif intent=='OUT_OF_SCOPE':row['critical_case']='sos_negative'
                    elif intent in ('MEDICATION_TAKEN','MEDICATION_SKIP','MEDICATION_SNOOZE'):row['critical_case']='medication_target'
                    rows.append(row)
    unique={canonical(r['text']):r for r in rows}
    return list(unique.values())


def prepare():
    if (DATA/'manifest.json').exists():raise FileExistsError('Frozen v5.1 data already exist')
    DATA.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True,parents=True)
    old={s:read_rows(ROOT/f'data_v51/{s}.jsonl') for s in ('train','validation')}
    reserved=[r for p in RESERVED for r in read_rows(ROOT/p)]
    old_meta={s:legacy_enriched(r) for s,r in old.items()}; reserved_meta=legacy_enriched(reserved)
    proposed={s:generate(s) for s in ('fresh_holdout','train','validation')}
    for rows in proposed.values():validate_rows(rows)
    fresh,h1=quarantine(proposed['fresh_holdout'],old_meta['train']+old_meta['validation']+reserved_meta,'fresh_before_freeze')
    train,h2=quarantine(proposed['train'],old_meta['validation']+reserved_meta+fresh,'train')
    val,h3=quarantine(proposed['validation'],old_meta['train']+train+reserved_meta+fresh,'validation')
    if set(r['intent'] for r in fresh)!=set(INTENTS):raise ValueError('Quarantine removed a holdout intent')
    if set(r['intent'] for r in old['validation']+val)!=set(INTENTS):raise ValueError('Quarantine removed a validation intent')
    parts={'train':old['train']+train,'validation':old['validation']+val,'fresh_holdout':fresh}
    isolation=verify_isolation(parts,reserved)
    alignment=alignment_check({'train_additions':train,'validation_additions':val,'fresh_holdout':fresh})
    for split,rows in parts.items():
        if split=='fresh_holdout':(DATA/f'{split}.jsonl').write_bytes(payload(rows))
        else:
            added=train if split=='train' else val
            (DATA/f'{split}.jsonl').write_bytes((ROOT/f'data_v51/{split}.jsonl').read_bytes()+payload(added))
            (DATA/f'{split}_additions.jsonl').write_bytes(payload(added))
    freeze={'path':'data_v52/fresh_holdout.jsonl','sha256':sha(DATA/'fresh_holdout.jsonl'),
            'rows':len(fresh),'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
            'use':'Final evaluation only; never training/checkpoint/threshold selection',
            'limitation':'Synthetic author-written wording families; not blinded independent human/clinical validation',
            'catalog_sha256':sha(ROOT/'v52_catalog.py')}
    (DATA/'fresh_holdout_frozen.json').write_text(json.dumps(freeze,indent=2)+'\n')
    report={'quarantined':{'fresh':h1,'train':h2,'validation':h3},'alignment':alignment,'isolation':isolation}
    (REPORT/'data_checks.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    manifest={'version':'5.2','splits':{s:stats(r,DATA/f'{s}.jsonl') for s,r in parts.items()},
              'sources':{p:sha(ROOT/p) for p in (*RESERVED,'data_v51/train.jsonl','data_v51/validation.jsonl','model_v51/tuned.safetensors','safety_router.py')},
              'holdout_freeze_sha256':sha(DATA/'fresh_holdout_frozen.json'),
              'generator_sha256':sha(Path(__file__)), 'catalog_sha256':sha(ROOT/'v52_catalog.py'),
              'lexicon_sha256':sha(ROOT/'resources/medicine_lexicon.json'),
              'legacy_prefix_unchanged':True,'additions':{'train':len(train),'validation':len(val)},
              'leakage_checks':isolation,'near_duplicate_policy':'v4 lexical/slot-masked quarantine; heuristic, not semantic proof',
              'sampling':'inverse-sqrt intent counts with replacement; reported realized counts each epoch',
              'augmentation':'25% of eligible medicine-bearing training rows per epoch; random mask or synthetic swap, same family; no augmentation of validation/holdout',
              'benchmark_roles':'All prior100/280/200/285 sets are exposed regressions; only data_v52/fresh_holdout is newly reserved'}
    (DATA/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({'splits':manifest['splits'],'additions':manifest['additions'],'quarantined_families':{k:len(v) for k,v in report['quarantined'].items()}},indent=2))

if __name__=='__main__':prepare()
