"""Deterministically expand training/validation and create an additional grouped test.

Original test/challenge/release files are byte-preserved. Synthetic profile IDs
are authoring metadata, NOT recorded speakers or evidence of speaker generalization.
"""
import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path
from string import Formatter

from build_hard_data import EXTENDED
from generate_data import ROOT, canonical, read_rows, validate, write_rows
from v3_catalog import FAMILIES, LANGUAGES

SPLITS = ('train', 'validation', 'novel_test')
LABELS = {'M': 'MEDICINE', 'M2': 'MEDICINE', 'DATE': 'DATE', 'TIME': 'TIME',
          'DURATION': 'DURATION', 'WELLNESS': 'WELLNESS', 'CAREGIVER': 'CAREGIVER', 'LOCATION': 'LOCATION'}
MEDS = {
 'en': {
 'train': ['Dolo 650 mg tablet','Velmora 10 mg capsule','Novirel SR 20 mg tablet','Zefrila Forte','my morning blood pressure tablet','the tablet for acidity','the sugar medicine','my small white BP pill'],
 'validation': ['Zonpeva 25 mg tablet','Rilvaxa XL capsule','Qastiven SR 5 mg','the pill for blood pressure after dinner','my diabetes tablet before breakfast'],
 'novel_test': ['Lumqeta 50 mg tablet','Pelnuvor MR capsule','Cazvirel 2.5 mg','the acidity tablet after lunch','my evening pressure medicine']},
 'hi': {
 'train': ['डोलो ६५० एमजी टैबलेट','वेलमोरा १० एमजी कैप्सूल','नोविरेल एसआर २० एमजी गोली','ज़ेफ्रिला फोर्ट','सुबह वाली बीपी की गोली','शुगर की दवा','पेट की जलन वाली गोली','छोटी सफेद ब्लड प्रेशर की गोली'],
 'validation': ['ज़ोनपेवा २५ एमजी टैबलेट','रिलवैक्सा एक्सएल कैप्सूल','कास्टिवेन एसआर ५ एमजी','रात के खाने के बाद वाली दबाव की गोली','नाश्ते से पहले की मधुमेह की दवा'],
 'novel_test': ['लुमकेटा ५० एमजी टैबलेट','पेलनुवोर एमआर कैप्सूल','काज़विरेल २.५ एमजी','दोपहर के खाने के बाद की एसिडिटी की गोली','शाम की प्रेशर की दवा']},
 'mr': {
 'train': ['डोलो ६५० एमजी टॅबलेट','वेलमोरा १० एमजी कॅप्सूल','नोविरेल एसआर २० एमजी गोळी','झेफ्रिला फोर्ट','सकाळची बीपीची गोळी','पित्ताची गोळी','साखरेची गोळी','पांढरी छोटी रक्तदाबाची गोळी'],
 'validation': ['झोनपेवा २५ एमजी टॅबलेट','रिलव्हॅक्सा एक्सएल कॅप्सूल','कास्टिवेन एसआर ५ एमजी','रात्री जेवणानंतरची दाबाची गोळी','नाश्त्याआधीची मधुमेहाची गोळी'],
 'novel_test': ['लुमकेटा ५० एमजी टॅबलेट','पेलनुवोर एमआर कॅप्सूल','काझविरेल २.५ एमजी','दुपारच्या जेवणानंतरची आम्लपित्ताची गोळी','संध्याकाळची प्रेशरची गोळी']}}
EXTRA = {
 'en': {
 'TIME':['eight oclock in the morning','7:20 PM','before supper','after waking up','at four fifteen','the early afternoon'],
 'DURATION':['ten minutes','twenty five minutes','a quarter hour','ninety seconds','one and a half hours','three more minutes'],
 'DATE':['next Tuesday','the coming weekend','the 18th of June','the day following tomorrow','this Friday'],
 'WELLNESS':['my knees ache mildly after walking','my stomach feels a little unsettled since lunch','I slept well and woke feeling refreshed','I have more strength in my legs this afternoon','I am a bit sore but the pain has eased','I feel calm and have no trouble resting','the tiredness comes and goes through the day'],
 'DISTRESS':['I am on the floor and cannot get back up','I cannot draw a full breath right now','my chest feels tight and I am frightened','I collapsed and cannot reach the door','I suddenly cannot move my arm','I am trapped alone and cannot stand'],
 'PAST_DISTRESS':['I needed rescue after a fall','I called for urgent medical help','I was unable to stand after slipping','someone raised an emergency alarm for me'],
 'HYPOTHETICAL':['I were to need urgent support next month','I should become stuck alone someday','someone falls while I am away'],
 'TOPIC':['the accessibility settings','the tutorial on my phone','the sample training screen','the recorded demonstration','the emergency contact menu','the printed user guide'],
 },
 'hi': {
 'TIME':['सुबह सात बजे','रात दस बजकर बीस मिनट','खाना खाने से पहले','जागने के बाद','दोपहर सवा चार बजे','शाम ढलते समय'],
 'DURATION':['दस मिनट','पच्चीस मिनट','सवा घंटा','नब्बे सेकंड','डेढ़ घंटे','तीन मिनट और'],
 'DATE':['आने वाले मंगलवार','इसी सप्ताहांत','अठारह जून','अगले महीने की पहली तारीख','इस शुक्रवार'],
 'WELLNESS':['चलने के बाद घुटनों में हल्का दर्द है','दोपहर से पेट थोड़ा असहज लग रहा है','रात को अच्छी नींद आई और अब ताज़गी है','आज पैरों में पहले से ज़्यादा ताकत है','थोड़ा दर्द था लेकिन अब कम हुआ है','मन शांत है और आराम करने में कठिनाई नहीं','दिन भर थकावट कभी कम कभी ज़्यादा है'],
 'DISTRESS':['फर्श पर पड़ी हूँ और उठ नहीं पा रही','अभी पूरी साँस नहीं ले पा रहा हूँ','सीने में जकड़न है और बहुत डर लग रहा है','गिर गया हूँ और दरवाज़े तक नहीं पहुँच सकता','अचानक हाथ हिल नहीं रहा है','अकेली फँस गई हूँ और खड़ी नहीं हो पा रही'],
 'PAST_DISTRESS':['गिरने पर मुझे बचाने कोई आया था','मैंने तुरंत इलाज की मदद माँगी थी','फिसलने के बाद खड़ा नहीं हो पा रहा था','मेरे लिए आपात अलार्म लगाया गया था'],
 'HYPOTHETICAL':['अगले महीने तुरंत मदद की ज़रूरत पड़े','कभी अकेली फँस जाऊँ','मेरे बाहर रहते कोई गिर जाए'],
 'TOPIC':['फ़ोन की सेटिंग','फोन का प्रशिक्षण पाठ','अभ्यास की स्क्रीन','रिकॉर्ड किया हुआ प्रदर्शन','आपात संपर्क का मेनू','छपी हुई उपयोगकर्ता पुस्तिका'],
 },
 'mr': {
 'TIME':['सकाळी सात वाजता','रात्री दहा वीसला','जेवायच्या आधी','झोपेतून उठल्यावर','दुपारी सव्वा चारला','संध्याकाळ होताना'],
 'DURATION':['दहा मिनिटांनी','पंचवीस मिनिटांनी','सव्वा तासाने','नव्वद सेकंदांनी','दीड तासाने','आणखी तीन मिनिटांनी'],
 'DATE':['येणाऱ्या मंगळवारी','याच आठवड्याच्या शेवटी','अठरा जूनला','पुढील महिन्याच्या पहिल्या दिवशी','या शुक्रवारी'],
 'WELLNESS':['चालल्यानंतर गुडघ्यात थोडे दुखते','दुपारपासून पोट थोडे अस्वस्थ वाटते','रात्री चांगली झोप झाली आणि आता ताजेतवाने वाटते','आज पायात पूर्वीपेक्षा जास्त बळ आहे','थोडी वेदना होती पण आता कमी झाली','मन शांत आहे आणि आराम करता येतोय','दिवसभर थकवा कमी जास्त होत आहे'],
 'DISTRESS':['जमिनीवर पडलोय आणि मला उठता येईना','आत्ता पूर्ण श्वास घेता येत नाही','छातीत दडपण आहे आणि खूप भीती वाटते','कोसळले आहे आणि दारापर्यंत जाता येत नाही','अचानक हात हलवता येत नाही','एकटी अडकले आहे आणि उभे राहता येत नाही'],
 'PAST_DISTRESS':['पडल्यावर मला सोडवायला कुणीतरी आले होते','मी तातडीच्या उपचारासाठी मदत मागितली होती','घसरल्यावर उभे राहता येत नव्हते','माझ्यासाठी आपत्कालीन अलार्म लावला होता'],
 'HYPOTHETICAL':['पुढल्या महिन्यात तातडीची मदत लागली','कधीतरी एकटा अडकलो','मी बाहेर असताना कुणी पडले'],
 'TOPIC':['फोनची सेटिंग','फोनवरील प्रशिक्षण धडा','सरावाची स्क्रीन','रेकॉर्ड केलेले प्रात्यक्षिक','आपत्कालीन संपर्काचा मेनू','छापील वापरकर्ता पुस्तिका'],
 }}
ROMAN_MEDS = {
 'hi-en': {'train':['subah wali BP ki goli','sugar ki goli','pet ki jalan wali tablet'], 'validation':['raat ke khane ke baad wali pressure tablet'], 'novel_test':['dopahar wali acidity tablet']},
 'mr-en': {'train':['sugar chi goli','sakali chi BP chi goli','pittachi goli'], 'validation':['ratri jevananantarchi pressure tablet'], 'novel_test':['duparchi acidity chi goli']}}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def template_catalog() -> dict[str, str]:
    lookup = {}
    for primary in ('en','hi','mr'):
        for tier in ('templates','hard'):
            catalog=json.loads((ROOT/f'{tier}_{primary}.json').read_text())
            for lang,intents in catalog.items():
                for intent,splits in intents.items():
                    for split,templates in splits.items():
                        for index,template in enumerate(templates):
                            signature=hashlib.sha256(canonical(template).encode()).hexdigest()[:16]
                            lookup[f'v2/{tier}/{lang}/{intent}/{signature}']=template
                            if tier=='templates':lookup[f'{lang}/{intent}/{split}/{index:02d}']=template
    return lookup


def verify_source_template_groups() -> dict:
    """Check slot-normalized structures across legacy and new authoring families."""
    catalog = template_catalog()
    owners = {}
    aliases = {'M': 'MEDICINE', 'M2': 'MEDICINE', 'D': 'MEDICINE',
               'MED_DESCRIPTION': 'MEDICINE', 'DISTRACTOR_MEDICINE': 'MEDICINE',
               'CARE_ROLE': 'CAREGIVER'}
    def register(template: str, split: str) -> None:
        pieces = []
        for literal, slot, _, _ in Formatter().parse(template):
            pieces.append(literal)
            if slot is not None:
                pieces.append('{' + aliases.get(slot, slot) + '}')
        signature = canonical(''.join(pieces))
        if owners.setdefault(signature, split) != split:
            raise ValueError(f'Source template structure leaks across splits: {template}')
    for split in ('train', 'validation', 'test'):
        for row in read_rows(ROOT / 'data_v2' / f'{split}.jsonl'):
            register(catalog[row['template_id']], split)
    for split, families in FAMILIES.items():
        for _, _, translations in families:
            for template in translations:
                register(template, split)
    return {'structures_checked': len(owners), 'cross_split_structures': 0,
            'scope': 'all legacy template rows including original test, plus all v3 templates; hand-authored holdouts checked by normalized text'}


def legacy_rows(split: str, catalog: dict[str,str]) -> list[dict]:
    rows=read_rows(ROOT/'data_v2'/f'{split}.jsonl')
    for row in rows:
        template=catalog[row['template_id']]
        signature=hashlib.sha256(canonical(template).encode()).hexdigest()[:20]
        row['template_group']='legacy/'+signature
        row['synthetic_profile_id']='legacy-template-profile/'+signature
        row['speaker_provenance']='no_recorded_speaker; profile derived from template'
        row['candidate_medicines']=[dict(e,target=True) for e in row['entities'] if e['label']=='MEDICINE']
        literals=[]; slots=[]
        for literal,slot,_,_ in Formatter().parse(template):
            literals.append(re.escape(literal))
            if slot is not None:literals.append('(.+?)');slots.append(slot)
        match=re.fullmatch(''.join(literals),row['text'])
        if match is None:raise ValueError(f"Cannot recover source template for {row['id']}")
        for index,slot in enumerate(slots,start=1):
            if slot=='DISTRACTOR_MEDICINE':
                a,b=match.span(index);row['candidate_medicines'].append({'start':a,'end':b,'text':row['text'][a:b],'label':'MEDICINE','target':False})
        if row['intent']=='OUT_OF_SCOPE':
            row['entities']=[]
            row['candidate_medicines']=[]
    return rows


def pool(language: str, slot: str, split: str) -> list[str]:
    primary=language.split('-')[0]
    if slot in ('M','D','M2'):
        values=list(MEDS[primary][split])
        if '-' in language:values+=MEDS['en'][split]+ROMAN_MEDS[language][split]
        return values
    if slot in EXTRA[primary]:
        values=list(EXTRA[primary][slot])
        if '-' in language and slot in ('TIME','DURATION','DATE','WELLNESS','DISTRESS'):values+=EXTRA['en'][slot]
        return values
    return list(EXTENDED[primary]['CARE_ROLE' if slot=='CAREGIVER' else slot])


def render_v3(template: str, values: dict[str,str], intent: str) -> tuple[str,list[dict],list[dict]]:
    text='';entities=[];candidates=[]
    for literal,slot,_,_ in Formatter().parse(template):
        text+=literal
        if slot is None:continue
        value=values[slot];start=len(text);text+=value
        entity={'label':LABELS.get(slot,'MEDICINE'),'start':start,'end':len(text),'text':value}
        if slot in LABELS and intent!='OUT_OF_SCOPE':entities.append(entity)
        if slot in ('M','D','M2') and intent!='OUT_OF_SCOPE':candidates.append(dict(entity,target=slot!='D'))
    return text,entities,candidates


def check_groups(parts: dict[str,list[dict]]) -> dict:
    owners={};profiles={};wording={};skeleton_owners={}
    for split,rows in parts.items():
        for row in rows:
            textkey=canonical(row['text'])
            if textkey in wording:raise ValueError(f"Repeated text: {row['id']} and {wording[textkey]}")
            wording[textkey]=split
            for field,registry in [('template_group',owners),('synthetic_profile_id',profiles)]:
                if group:=row.get(field):
                    if registry.setdefault(group,split)!=split:raise ValueError(f'{field} crosses splits: {group}')
            if signature:=row.get('template_signature'):
                if skeleton_owners.setdefault(signature,split)!=split:raise ValueError('Template wording crosses splits')
    return {'exact_text_overlap':0,'template_group_overlap':0,'synthetic_profile_overlap':0,
            'real_speaker_separation':'not measurable: archive contains no recordings or speaker IDs',
            'groups':len(owners),'synthetic_profiles':len(profiles)}


def build(output: Path, seed: int = 311) -> None:
    registry_checks=verify_source_template_groups()
    rng=random.Random(seed);catalog=template_catalog()
    rows={s:legacy_rows(s,catalog) for s in ('train','validation')}
    rows['novel_test']=[]
    reserved={s:read_rows(ROOT/'data_v2'/f'{s}.jsonl') for s in ('test','challenge')}
    reserved['release']=read_rows(ROOT/'model_v2/release_references.jsonl')
    used={canonical(r['text']) for part in list(rows.values())+list(reserved.values()) for r in part}
    added=Counter();filtered=0
    for split,families in FAMILIES.items():
        for number,(intent,phenomenon,translations) in enumerate(families):
            group=f'v3/{split}/{number:02d}/{phenomenon}'
            for language,template in zip(LANGUAGES,translations,strict=True):
                signature=canonical(template)
                slots=list(dict.fromkeys(slot for _,slot,_,_ in Formatter().parse(template) if slot))
                limit=(28 if 'target' in phenomenon else 16) if split=='train' else 7
                count=0
                for attempt in range(limit*30):
                    values={slot:rng.choice(pool(language,slot,split)) for slot in slots}
                    if 'M' in values and 'D' in values and values['M']==values['D']:continue
                    if 'M' in values and 'M2' in values and values['M']==values['M2']:continue
                    text,entities,candidates=render_v3(template,values,intent)
                    key=canonical(text)
                    if key in used:filtered+=1;continue
                    used.add(key)
                    critical='medication_target' if 'D' in slots and intent in ('MEDICATION_TAKEN','MEDICATION_SKIP','MEDICATION_SNOOZE') else 'sos_positive' if intent=='SOS_REQUEST' else 'sos_negative' if intent=='OUT_OF_SCOPE' and phenomenon not in ('quoted_dose','dose_advice','third_party_dose') else None
                    row={'id':f'{group}/{language}/{count:03d}','text':text,'language':language,'intent':intent,
                         'entities':entities,'candidate_medicines':candidates,'template_id':group,'template_group':group,
                         'template_signature':signature,'synthetic_profile_id':f'synthetic/{split}/{language}/{number%4}',
                         'speaker_provenance':'synthetic authoring profile; no audio or real speaker',
                         'source':'synthetic_v3','phenomenon':phenomenon}
                    if critical:row['critical_case']=critical
                    rows[split].append(row);added[split]+=1;count+=1
                    if count==limit:break
    validate(rows|reserved)
    checks=check_groups(rows|reserved)
    output.mkdir(exist_ok=True,parents=True)
    for split,items in rows.items():
        rng.shuffle(items);write_rows(output/f'{split}.jsonl',items)
    for split in ('test','challenge'):
        shutil.copyfile(ROOT/'data_v2'/f'{split}.jsonl',output/f'{split}.jsonl')
    frozen={str(p.relative_to(ROOT)):digest(p) for p in [ROOT/'data_v2/test.jsonl',ROOT/'data_v2/challenge.jsonl',ROOT/'model_v2/release_references.jsonl']}
    manifest={'seed':seed,'annotation_policy':'action-relevant spans; OUT_OF_SCOPE has no action slots; target medicines only; whole condition aliases include strength/form; no medication advice',
              'profile_note':'Synthetic profiles are not speakers. Legacy profile IDs derive from source template groups; real speaker generalization remains untested.',
              'release_use':'Audited v2 errors; release is a regression benchmark, not an unseen estimate. No release predictions used for v3 selection.',
              'frozen_sha256':frozen,'leakage_checks':checks,'source_template_checks':registry_checks,
              'augmentation_rows':dict(added),'deduplicated_attempts':filtered,'splits':{}}
    for split,items in rows.items():
        manifest['splits'][split]={'rows':len(items),'sha256':digest(output/f'{split}.jsonl'),'language':dict(Counter(r['language'] for r in items)),
                                 'intent':dict(Counter(r['intent'] for r in items)),'templates':len({r['template_group'] for r in items}),
                                 'distractor_examples':sum(any(not c['target'] for c in r['candidate_medicines']) for r in items)}
    (output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__=='__main__':
    build(ROOT/'data_v3')
