"""Append grouped v4 development data; reserve and freeze a fresh holdout first.

Raw v3 train/validation bytes are exact prefixes. No model is loaded or scored here.
Near duplicate checks are documented lexical/structural heuristics, not proof of
semantic independence. Translated/reversed variants are quarantined as families.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import re
from string import Formatter

from generate_data import ROOT, INTENTS, canonical, read_rows
from build_v3_data import template_catalog
from v3_catalog import FAMILIES as V3_FAMILIES
from fresh_v4_holdout_catalog import HOLDOUT_FAMILIES
from v4_catalog import DEVELOPMENT_FAMILIES, LANGUAGES

LABELS={'M':'MEDICINE','D':'MEDICINE','DATE':'DATE','TIME':'TIME','DURATION':'DURATION','WELLNESS':'WELLNESS','CAREGIVER':'CAREGIVER','LOCATION':'LOCATION'}
ALIASES={'med':'MEDICINE','other':'MEDICINE','dur':'DURATION','loc':'LOCATION','M':'MEDICINE','D':'MEDICINE','M2':'MEDICINE','MED_DESCRIPTION':'MEDICINE','DISTRACTOR_MEDICINE':'MEDICINE','CARE_ROLE':'CAREGIVER','PAST':'CONTEXT','DISTRESS':'CONTEXT','PAST_DISTRESS':'CONTEXT'}
BASE=ROOT.parent/'Saarthi_training_expansion'
REPORT=ROOT/'reports/v4_data'
OUT=ROOT/'data_v4'

# Disjoint surface pools. These are fictional names and text examples, not medical advice.
STEMS={
 'train':{'en':['Lenvora','Prudelin','Fazurix','Brelanta'],'hi':['लेनवोरा','प्रुडेलिन','फाज़ुरिक्स','ब्रेलांटा'],'mr':['लेनवोरा','प्रुडेलिन','फाझुरिक्स','ब्रेलांटा']},
 'validation':{'en':['Cevruxa','Vempolin','Tasverin','Melqora'],'hi':['सेवरुक्सा','वेम्पोलिन','तासवेरीन','मेलकोरा'],'mr':['सेव्हरुक्सा','व्हेम्पोलिन','तासव्हेरिन','मेलकोरा']},
 'fresh_holdout':{'en':['Nuvessia','Darvequin','Falquorin','Zimovex'],'hi':['नुवेसिया','दार्वेक्विन','फाल्कोरिन','ज़िमोवेक्स'],'mr':['नुवेसिया','दार्वेक्विन','फाल्कोरिन','झिमोव्हेक्स']}}
SUFFIX={'en':[' Retard',' 30 mg tablet',' XL capsule',' Forte'],'hi':[' रिटार्ड',' ३० एमजी टैबलेट',' एक्सएल कैप्सूल',' फोर्ट'],'mr':[' रिटार्ड',' ३० एमजी टॅबलेट',' एक्सएल कॅप्सूल',' फोर्ट']}
POOLS={
 'train':{
 'en':{'DATE':['this coming Saturday','the eighth of March','next Wednesday','the day before Friday'],'TIME':['ten past eight in the morning','six forty five','half past ten at night','twenty past one'],'DURATION':['thirteen minutes','twenty two minutes','an additional quarter hour','thirty five seconds'],
 'WELLNESS':['I have felt less stiff since getting out of bed','my legs are sore but I can move about comfortably','I felt drowsy before breakfast and more alert afterwards','my appetite has improved although my shoulders still ache','I have been resting calmly without the earlier restlessness','the tightness in my back eases when I sit and rest','my eyes feel heavy but I managed a quiet afternoon','I feel cheerful even though my knees are a little sore'],
 'PAST':['I asked for a rescue team two days ago','I needed somebody to lift me up during last month’s fall','the emergency call happened during yesterday’s visit','an urgent message was sent for me last weekend'],
 'DISTRESS':['my knees gave way and I cannot get off the ground','I am gasping and there is nobody beside me','I cannot keep myself upright and am scared','my body has gone weak and I cannot reach anyone']},
 'hi':{'DATE':['इसी आने वाले शनिवार','आठ मार्च','अगले बुधवार','शुक्रवार से एक दिन पहले'],'TIME':['सुबह आठ बजकर दस मिनट','शाम पौने सात बजे','रात साढ़े दस बजे','दोपहर एक बजकर बीस मिनट'],'DURATION':['तेरह मिनट','बाईस मिनट','एक चौथाई घंटा और','पैंतीस सेकंड'],
 'WELLNESS':['बिस्तर से उठने के बाद अकड़न कुछ कम लग रही है','पैर दुख रहे हैं लेकिन आराम से चल फिर सकती हूँ','नाश्ते से पहले उनींदा था और बाद में अधिक सतर्क लगा','भूख बढ़ी है हालांकि कंधों में अभी दर्द है','पहले की बेचैनी के बिना शांति से आराम कर रही हूँ','बैठकर आराम करने पर पीठ का खिंचाव कम होता है','आँखें भारी हैं लेकिन दोपहर शांत बीती','घुटनों में थोड़ा दर्द है फिर भी मन खुश है'],
 'PAST':['दो दिन पहले मैंने बचाव दल बुलाने को कहा था','पिछले महीने गिरने पर मुझे उठाने कोई आया था','कल की मुलाकात में आपात कॉल की गई थी','बीते सप्ताहांत मेरे लिए तत्काल संदेश भेजा गया था'],
 'DISTRESS':['घुटने मुड़ गए और जमीन से उठ नहीं पा रहा हूँ','हांफ रही हूँ और पास में कोई नहीं है','सीधा खड़ा नहीं रह पा रहा और डर लग रहा है','शरीर ढीला पड़ गया है और किसी तक पहुँच नहीं सकता']},
 'mr':{'DATE':['येत्या शनिवारी','आठ मार्चला','पुढील बुधवारी','शुक्रवारच्या आदल्या दिवशी'],'TIME':['सकाळी आठ वाजून दहा मिनिटांनी','संध्याकाळी पावणेसात वाजता','रात्री साडेदहा वाजता','दुपारी एक वाजून वीस मिनिटांनी'],'DURATION':['तेरा मिनिटे','बावीस मिनिटे','आणखी पाव तास','पस्तीस सेकंद'],
 'WELLNESS':['बिछान्यातून उठल्यापासून आखडलेपणा थोडा कमी आहे','पाय दुखतात पण आरामात फिरता येते','नाश्त्याआधी गुंगी होती आणि नंतर जास्त जागृत वाटले','भूक सुधारली आहे पण खांदे अजून दुखतात','आधीची बेचैनी नाही आणि शांतपणे आराम करतेय','बसून विश्रांती घेतल्यावर पाठीचा ताण कमी होतो','डोळे जड आहेत पण दुपार शांत गेली','गुडघे थोडे दुखत असूनही मन आनंदी आहे'],
 'PAST':['दोन दिवसांपूर्वी बचाव पथक बोलवायला सांगितले होते','गेल्या महिन्यात पडल्यावर मला उठवायला कोणी आले होते','कालच्या भेटीत आपत्कालीन कॉल केला होता','मागील आठवड्याच्या शेवटी माझ्यासाठी तातडीचा संदेश गेला होता'],
 'DISTRESS':['गुडघे वाकले आणि जमिनीवरून उठता येत नाही','धाप लागतेय आणि जवळ कुणीच नाही','सरळ उभे राहता येत नाही आणि भीती वाटतेय','अंग गळून गेले आहे आणि कोणापर्यंत पोहोचता येत नाही']}},
 'validation':{
 'en':{'DATE':['the next Sunday','April the fourth','this coming Thursday','the final day of May'],'TIME':['a quarter to eight at night','nine in the morning','three twenty in the afternoon','five minutes past noon'],'DURATION':['eighteen minutes','an extra twenty minutes','fifty seconds','two thirds of an hour'],
 'WELLNESS':['I have been sleeping lightly and waking with a sore neck','my balance feels better but I still tire on the stairs','I ate more comfortably today although I feel a little weak','the stiffness lasted through breakfast and then eased','my fingers feel less sore since I rested them','I feel hopeful but the heaviness in my legs remains'],
 'PAST':['the family called an ambulance for me earlier this year','I requested immediate aid during an old accident','I was helped off the stairs yesterday morning','my neighbour sent an urgent alert during the previous incident'],
 'DISTRESS':['I have slipped from the chair and cannot lift myself','I am struggling for air and cannot call anybody','I feel faint and cannot stay on my feet','I have become stuck on the floor by myself']},
 'hi':{'DATE':['अगले रविवार','चार अप्रैल','इस आने वाले गुरुवार','मई के अंतिम दिन'],'TIME':['रात पौने आठ बजे','सुबह नौ बजे','दोपहर तीन बजकर बीस मिनट','बारह बजकर पाँच मिनट'],'DURATION':['अठारह मिनट','बीस मिनट और','पचास सेकंड','चालीस मिनट का समय'],
 'WELLNESS':['हल्की नींद आती है और उठने पर गर्दन दुखती है','संतुलन बेहतर है लेकिन सीढ़ियों पर अभी भी थकता हूँ','आज खाना आराम से खाया हालांकि थोड़ी कमजोरी है','नाश्ते तक अकड़न रही फिर कम हो गई','आराम करने से उँगलियों का दर्द कम है','उम्मीद अच्छी है पर पैरों का भारीपन बाकी है'],
 'PAST':['साल के शुरू में परिवार ने मेरे लिए एम्बुलेंस बुलाई थी','एक पुरानी दुर्घटना में मैंने तत्काल मदद माँगी थी','कल सुबह सीढ़ियों से मुझे उठाया गया था','पिछली घटना में पड़ोसी ने तत्काल अलर्ट भेजा था'],
 'DISTRESS':['कुर्सी से फिसल गई हूँ और खुद नहीं उठ सकती','साँस के लिए जूझ रही हूँ और किसी को बुला नहीं पा रही','बेहोशी सी आ रही है और पैर टिक नहीं रहे','अकेली फर्श पर अटक गई हूँ']},
 'mr':{'DATE':['पुढील रविवारी','चार एप्रिलला','या येणाऱ्या गुरुवारी','मे महिन्याच्या शेवटच्या दिवशी'],'TIME':['रात्री पावणेआठ वाजता','सकाळी नऊ वाजता','दुपारी तीन वाजून वीस मिनिटांनी','बारा वाजून पाच मिनिटांनी'],'DURATION':['अठरा मिनिटे','आणखी वीस मिनिटे','पन्नास सेकंद','चाळीस मिनिटांचा अवधी'],
 'WELLNESS':['हलकी झोप लागते आणि उठल्यावर मान दुखते','तोल सुधारला पण जिन्यावर अजून थकते','आज जेवण नीट झाले पण थोडा अशक्तपणा आहे','नाश्त्यापर्यंत आखडलेपणा होता मग कमी झाला','आराम केल्याने बोटांचे दुखणे कमी आहे','आशावादी वाटते पण पायांचा जडपणा शिल्लक आहे'],
 'PAST':['वर्षाच्या सुरुवातीला कुटुंबाने माझ्यासाठी रुग्णवाहिका बोलावली होती','जुन्या अपघातात मी तातडीची मदत मागितली होती','काल सकाळी मला जिन्यावरून उचलले होते','मागील प्रसंगात शेजाऱ्याने तातडीचा अलर्ट पाठवला होता'],
 'DISTRESS':['खुर्चीवरून घसरले आहे आणि स्वतः उठता येत नाही','श्वासासाठी धडपडतेय आणि कोणाला हाक मारता येत नाही','बेशुद्ध पडल्यासारखे होतेय आणि पायावर उभे राहता येत नाही','एकटी जमिनीवर अडकले आहे']}},
 'fresh_holdout':{
 'en':{'DATE':['the second Friday in October','October the nineteenth','the first Monday of July','the twenty seventh of August'],'TIME':['a quarter past nine at night','seven minutes to eleven','four thirty five in the afternoon','a quarter before midday'],'DURATION':['twenty three minutes','fifty five minutes','seventy seconds','an additional eight minutes'],
 'WELLNESS':['I woke with more energy but my ankles still feel tender','my hands have been steady although I was restless overnight','I walked to the kitchen comfortably and then felt worn out','my headache has eased while the tiredness comes back in the evening'],
 'PAST':['my family sought rescue when I slipped last winter','I sent for emergency assistance during an incident long ago','a neighbour lifted me after the old fall on the veranda','I was taken for urgent care on a previous holiday'],
 'DISTRESS':['I have crumpled by the doorway and cannot raise myself','my breathing is getting difficult while I am alone','I cannot move away from where I have fallen','I am losing my balance and have no one to hold onto'],
 'CAREGIVER':['my cousin','my younger niece','the family caregiver','my grandson'],
 'LOCATION':['the eastern stairwell','the pharmacy porch','the courtyard steps','the side corridor']},
 'hi':{'DATE':['अक्टूबर के दूसरे शुक्रवार','उन्नीस अक्टूबर','जुलाई के पहले सोमवार','सत्ताईस अगस्त'],'TIME':['रात सवा नौ बजे','ग्यारह बजने में सात मिनट','दोपहर चार बजकर पैंतीस मिनट','दोपहर बारह से पंद्रह मिनट पहले'],'DURATION':['तेईस मिनट','पचपन मिनट','सत्तर सेकंड','आठ मिनट और'],
 'WELLNESS':['उठते समय अधिक ऊर्जा थी लेकिन टखने अभी नाजुक लगते हैं','हाथ स्थिर रहे हैं हालांकि रात भर बेचैनी थी','रसोई तक आराम से चली फिर बहुत थकान लगी','सिरदर्द कम हुआ है जबकि शाम को थकान वापस आती है'],
 'PAST':['पिछली सर्दी में फिसलने पर परिवार ने मुझे बचाने मदद माँगी थी','बहुत पुरानी घटना में मैंने आपात सहायता बुलाई थी','बरामदे में पुराने गिरने के बाद पड़ोसी ने मुझे उठाया था','एक पिछली छुट्टी पर मुझे तत्काल इलाज के लिए ले गए थे'],
 'DISTRESS':['दरवाज़े के रास्ते में गिर गई हूँ और उठ नहीं सकती','अकेले रहते साँस लेने में कठिनाई बढ़ रही है','जहाँ गिरी हूँ वहाँ से हिल नहीं पा रही','संतुलन खो रही हूँ और सहारा देने वाला कोई नहीं है'],
 'CAREGIVER':['मेरे चचेरे भाई','मेरी छोटी भतीजी','परिवार के देखभालकर्ता','मेरे नाती'],
 'LOCATION':['पूर्वी सीढ़ियों','दवा दुकान के बरामदे','आँगन की सीढ़ियों','बगल के गलियारे']},
 'mr':{'DATE':['ऑक्टोबरच्या दुसऱ्या शुक्रवारी','एकोणीस ऑक्टोबरला','जुलैच्या पहिल्या सोमवारी','सत्तावीस ऑगस्टला'],'TIME':['रात्री सव्वानऊ वाजता','अकरा वाजायला सात मिनिटे असताना','दुपारी चार वाजून पस्तीस मिनिटांनी','दुपारी बाराच्या पंधरा मिनिटे आधी'],'DURATION':['तेवीस मिनिटे','पंचावन्न मिनिटे','सत्तर सेकंद','आणखी आठ मिनिटे'],
 'WELLNESS':['उठल्यावर अधिक उत्साह होता पण घोटे अजून हळवे वाटतात','हात स्थिर होते पण रात्रभर बेचैनी होती','स्वयंपाकघरापर्यंत आरामात चालले आणि मग दमले','डोकेदुखी कमी झाली पण संध्याकाळी थकवा परत येतो'],
 'PAST':['मागच्या हिवाळ्यात घसरल्यावर कुटुंबाने बचावासाठी मदत मागितली होती','खूप पूर्वीच्या प्रसंगात मी आपत्कालीन सहाय्य बोलावले होते','व्हरांड्यात पूर्वी पडल्यावर शेजाऱ्याने मला उठवले होते','आधीच्या सुट्टीत तातडीच्या उपचारासाठी नेले होते'],
 'DISTRESS':['दाराच्या वाटेत कोसळले आहे आणि उठता येत नाही','एकटी असताना श्वास घ्यायला वाढता त्रास होतोय','जिथे पडले तिथून हलता येत नाही','तोल जातोय आणि धरायला कुणीच नाही'],
 'CAREGIVER':['माझ्या चुलत भावाला','माझ्या धाकट्या भाचीला','कुटुंबाच्या काळजीवाहकाला','माझ्या नातवाला'],
 'LOCATION':['पूर्वेकडच्या जिन्यात','औषध दुकानाच्या ओसरीवर','अंगणाच्या पायऱ्यांवर','बाजूच्या मार्गिकेत']}}}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def structure(template):
    return canonical(''.join(literal+(' '+ALIASES.get(slot,slot)+' ' if slot else '') for literal,slot,_,_ in Formatter().parse(template)))


def render(template, values, intent):
    text='';entities=[];candidates=[]
    for literal,slot,_,_ in Formatter().parse(template):
        text+=literal
        if slot is None:continue
        value=values[slot];start=len(text);text+=value
        label=LABELS.get(slot)
        e={'label':label,'start':start,'end':len(text),'text':value}
        if label and slot!='D' and intent!='OUT_OF_SCOPE':entities.append(e)
        if slot in ('M','D') and intent!='OUT_OF_SCOPE':candidates.append(dict(e,target=slot=='M'))
    return text,entities,candidates


def values_for(split,lang,index,slots):
    primary=lang.split('-')[0];medlang='en' if '-' in lang and index%2==0 else primary
    stems=STEMS[split][medlang];pairs=[(stems[0],stems[1]),(stems[2],stems[3])]
    pair=pairs[(index//2)%len(pairs)]; pair=pair[::-1] if index%2 else pair
    suffix=SUFFIX[medlang][(index//2)%4]
    result={'M':pair[0]+suffix,'D':pair[1]+suffix}
    for slot in slots:
        if slot in result:continue
        value_language='en' if '-' in lang and index%2==0 and slot not in ('CAREGIVER','LOCATION') else primary
        pool=POOLS[split][value_language][slot]
        # Date/time/context permutations broaden examples without crossing families.
        result[slot]=pool[(index//2 if slot=='TIME' else index)%len(pool)]
        if slot=='WELLNESS' and split=='train' and index>=len(pool):
            join={'en':'; also, ','hi':'; साथ ही ','mr':'; तसेच '}[value_language]
            result[slot]+=join+pool[(index+3)%len(pool)]
    return result


def family_rows(split,families,variants):
    rows=[];seen=set()
    for family in families:
        group=family['family'];intent=family['intent']
        for lang,template in family['translations'].items():
            slots={slot for _,slot,_,_ in Formatter().parse(template) if slot}
            for index in range(variants):
                text,entities,candidates=render(template,values_for(split,lang,index,slots),intent)
                if canonical(text) in seen:continue
                seen.add(canonical(text))
                row={'id':f'v4/{group}/{lang}/{index:03d}','text':text,'language':lang,'intent':intent,'entities':entities,
                     'candidate_medicines':candidates,'template_id':group,'template_group':group,'wording_family':group,
                     'template_signature':structure(template),'wording_template':template,'source':'v4_targeted_synthetic',
                     'phenomenon':family['phenomenon'],'synthetic_profile_id':f'v4/{split}/{lang}/{group}',
                     'speaker_provenance':'synthetic authoring family, not a recorded speaker'}
                if family.get('critical_case'):row['critical_case']=family['critical_case']
                elif intent=='SOS_REQUEST':row['critical_case']='sos_positive'
                elif intent.startswith('MEDICATION_') and intent not in ('MEDICATION_LOOKUP',) and 'D' in slots:row['critical_case']='medication_target'
                elif intent=='OUT_OF_SCOPE' and 'PAST' in slots:row['critical_case']='sos_negative'
                rows.append(row)
    return rows


def supplement_rows():
    spec=importlib.util.spec_from_file_location('supplied_expansion',BASE/'build.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    generated={r['id']:r for r in read_rows(BASE/'generated_for_v4.jsonl')};enriched={}
    for lang,patterns in module.patterns.items():
        primary=lang.split('-')[0];durations,locations=module.details[primary]
        names=module.local if lang in ('hi','mr') else module.names
        suffix=['',' Plus',' XR',' 10 mg'] if names is module.names else ['',' प्लस',' एक्सआर',' १० एमजी']
        for n,(short_intent,original) in enumerate(patterns):
            template=original.replace('{med}','{M}').replace('{other}','{D}').replace('{dur}','{DURATION}').replace('{loc}','{LOCATION}')
            for i,j in itertools.product(range(8),range(4)):
                target=names[i]+suffix[j];other=names[i]+suffix[(j+1)%4] if i%2 else names[(i+1)%8]+suffix[j]
                for left,right in ((target,other),(other,target)):
                    values={'M':left,'D':right,'DURATION':durations[(i+j)%4],'LOCATION':locations[(i+j)%4]}
                    intent=module.intents.get(short_intent,short_intent);text,entities,candidates=render(template,values,intent)
                    ident='supp-'+hashlib.sha256(text.encode()).hexdigest()[:16]
                    if ident not in generated:continue
                    old=generated[ident]
                    if old['text']!=text or old['entities']!=entities:raise ValueError('Supplement reconstruction mismatch')
                    group=f'v4/supplement/family_{n:02d}'
                    row=dict(old,candidate_medicines=candidates,template_group=group,wording_family=group,
                             wording_template=template,template_signature=structure(template),synthetic_profile_id=f'{group}/{lang}',
                             speaker_provenance='synthetic authoring family, no recorded speaker')
                    if short_intent in ('TAKEN','SKIP','SNOOZE'):row['critical_case']='medication_target'
                    elif short_intent=='SOS_REQUEST':row['critical_case']='sos_positive'
                    elif short_intent=='OUT_OF_SCOPE':row['critical_case']='sos_negative'
                    enriched[ident]=row
    if enriched.keys()!=generated.keys():raise ValueError('Missing reconstructed supplement rows')
    return list(enriched.values())


def legacy_enriched(rows):
    """Temporary audit metadata only; never written over original/copied legacy rows."""
    catalog=template_catalog();result=[]
    for row in rows:
        item=dict(row)
        template=catalog.get(row.get('template_id'))
        if row.get('source')=='synthetic_v3':
            group=row['template_group'].split('/');split=group[1];number=int(group[2]);template=V3_FAMILIES[split][number][2][LANGUAGES.index(row['language'])]
        if template:item['template_signature']=structure(template)
        else:
            text=row['text']; spans=sorted(row['entities'],key=lambda e:e['start'],reverse=True)
            for entity in spans:text=text[:entity['start']]+' '+entity['label']+' '+text[entity['end']:]
            item['template_signature']=canonical(text)
        item['wording_family']=row.get('template_group',row.get('template_id',row['id']))
        result.append(item)
    return result


def grams(text,n=3):
    words=text.split()
    return {' '.join(words[i:i+n]) for i in range(max(1,len(words)-n+1))}


class NearIndex:
    """Candidate-indexed lexical and slot-masked SequenceMatcher comparisons."""
    def __init__(self,rows):
        self.rows={};self.channels={};self.inverted={};self.exact={}
        for row in rows:self.exact.setdefault(canonical(row['text']),row)
        for channel in ('text','template_signature'):
            # A hundred slot substitutions must not crowd out a different
            # wording family in the bounded candidate search.
            representatives={}
            for row in rows:
                representatives.setdefault((row['language'],canonical(row[channel])),row)
            channel_rows=list(representatives.values())
            values=[canonical(r[channel]) for r in channel_rows];index=defaultdict(set)
            for i,(row,value) in enumerate(zip(channel_rows,values)):
                for gram in grams(value,2):index[(row['language'],gram)].add(i)
            self.rows[channel]=channel_rows;self.channels[channel]=values;self.inverted[channel]=index
    def witness(self,row):
        exact=self.exact.get(canonical(row['text']))
        if exact is not None:
            return {'kind':'exact_text','other_id':exact['id'],'other_family':exact['wording_family'],'ratio':1.0,'channel':'text'}
        for channel in ('text','template_signature'):
            q=canonical(row[channel]);counts=Counter()
            for gram in grams(q,2):counts.update(self.inverted[channel].get((row['language'],gram),()))
            # Compare strongest 30 distinct witnesses per channel.
            for i,_ in counts.most_common(30):
                other=self.rows[channel][i];v=self.channels[channel][i]
                if q==v:
                    return {'kind':'exact_text' if channel=='text' else 'identical_structure','other_id':other['id'],'other_family':other['wording_family'],'ratio':1.0,'channel':channel}
                short,long=sorted((len(q.split()),len(v.split())))
                if short<6 or short/max(long,1)<.65:continue
                match=SequenceMatcher(None,q.split(),v.split(),autojunk=False)
                ratio=match.ratio();longest=max((b.size for b in match.get_matching_blocks()),default=0)
                if (channel=='text' and ratio>=.90) or (channel=='template_signature' and (ratio>=.84 or longest>=6 and longest/short>=.45)):
                    return {'kind':'near_duplicate','other_id':other['id'],'other_family':other['wording_family'],'ratio':ratio,'longest_shared_token_run':longest,'channel':channel}
        return None


def quarantine(candidates,reserved,label):
    index=NearIndex(reserved);excluded={};witnesses=[]
    for row in candidates:
        if row['wording_family'] in excluded:continue
        hit=index.witness(row)
        if hit:
            excluded[row['wording_family']]=hit;witnesses.append({'split':label,'id':row['id'],'text':row['text'],'family':row['wording_family'],**hit})
    return [r for r in candidates if r['wording_family'] not in excluded],witnesses


def stats(rows,path):
    return {'rows':len(rows),'sha256':sha(path),'by_language':dict(Counter(r['language'] for r in rows)),
            'by_intent':dict(Counter(r['intent'] for r in rows)),'critical_denominators':dict(Counter(r.get('critical_case') for r in rows if r.get('critical_case'))),
            'wording_families':len({r.get('wording_family',r.get('template_group',r['id'])) for r in rows})}


def dump_rows(path,rows):
    path.write_text(''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in rows),encoding='utf-8')


def prepare():
    OUT.mkdir(exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
    raw={s:read_rows(ROOT/'data_v3'/f'{s}.jsonl') for s in ('train','validation')}
    old={s:legacy_enriched(rows) for s,rows in raw.items()}
    reserved=[]
    for file in [ROOT/'data_v3/test.jsonl',ROOT/'data_v3/challenge.jsonl',ROOT/'data_v3/novel_test.jsonl',ROOT/'model_v2/release_references.jsonl']:
        reserved+=legacy_enriched(read_rows(file))
    # Fresh authoring is fixed and frozen before any development additions or tuning.
    fresh=family_rows('fresh_holdout',HOLDOUT_FAMILIES,4)
    fresh,fh_hits=quarantine(fresh,old['train']+old['validation']+reserved,'fresh_holdout')
    if set(r['intent'] for r in fresh)!=set(INTENTS):raise ValueError('Fresh holdout lost intent coverage during deduplication')
    if set(r['language'] for r in fresh)!=set(LANGUAGES):raise ValueError('Fresh holdout lost language coverage')
    path=OUT/'fresh_holdout.jsonl'
    if path.exists() and path.read_bytes()!=(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in fresh)).encode():
        raise ValueError('Refusing to change already frozen fresh holdout')
    dump_rows(path,fresh)
    frozen={'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'path':'data_v4/fresh_holdout.jsonl','sha256':sha(path),
            'catalog_sha256':sha(ROOT/'fresh_v4_holdout_catalog.py'),'selection_use':'final paired v3-v4 evaluation only; never tuning',
            'author_provenance':'Separate agent authored family templates without opening benchmark references or predictions; data constructor assigned distinct surface pools',
            'rows':len(fresh),'families':len({r['wording_family'] for r in fresh}),'critical_denominators':dict(Counter(r.get('critical_case') for r in fresh if r.get('critical_case'))),
            'rejected_families_before_freeze':fh_hits}
    frozen_file=OUT/'fresh_holdout_frozen.json'
    if not frozen_file.exists():frozen_file.write_text(json.dumps(frozen,ensure_ascii=False,indent=2)+'\n')
    else:frozen=json.loads(frozen_file.read_text())
    print('FRESH HOLDOUT FROZEN',json.dumps(frozen,ensure_ascii=False),flush=True)
    development={}
    for split,families in DEVELOPMENT_FAMILIES.items():
        definitions=[{'family':f'v4/{split}/{i:02d}/{phenomenon}','intent':intent,'phenomenon':phenomenon,'translations':dict(zip(LANGUAGES,translations))} for i,(intent,phenomenon,translations) in enumerate(families)]
        development[split]=family_rows(split,definitions,24 if split=='train' else 8)
    supplement=supplement_rows(); proposed_train=supplement+development['train']
    train_additions,train_hits=quarantine(proposed_train,old['validation']+reserved+fresh,'train_additions')
    val_additions,val_hits=quarantine(development['validation'],old['train']+train_additions+reserved+fresh,'validation_additions')
    # A second check protects accepted training families against accepted validation.
    train_additions,more_hits=quarantine(train_additions,val_additions,'train_vs_new_validation')
    train_hits+=more_hits
    allparts={'train':raw['train']+train_additions,'validation':raw['validation']+val_additions,'fresh_holdout':fresh}
    for split,added in [('train',train_additions),('validation',val_additions)]:
        original=(ROOT/'data_v3'/f'{split}.jsonl').read_bytes();suffix=''.join(json.dumps(row,ensure_ascii=False)+'\n' for row in added).encode()
        (OUT/f'{split}.jsonl').write_bytes(original+suffix)
        dump_rows(OUT/f'{split}_additions.jsonl',added)
    # Exact checks on the complete resulting corpora, not only metadata.
    owners={};exact=[];groups={}
    for split,rows in allparts.items():
        for row in rows:
            key=canonical(row['text'])
            if key in owners and owners[key][0]!=split:exact.append({'a':owners[key],'b':[split,row['id']]})
            owners[key]=(split,row['id'])
            family=row.get('wording_family',row.get('template_group'))
            if family and groups.setdefault(family,split)!=split:raise ValueError('Family crosses splits')
    if exact:raise ValueError('Exact cross-split duplicates remain')
    reserved_texts={canonical(row['text']):row['id'] for row in reserved}
    reserved_exact=[{'split':split,'id':row['id'],'reserved_id':reserved_texts[canonical(row['text'])]}
                    for split,rows in allparts.items() for row in rows if canonical(row['text']) in reserved_texts]
    if reserved_exact:raise ValueError(f'Exact overlap with legacy tests/regression: {reserved_exact[:3]}')
    # Document inherited overlap; old rows cannot be rewritten under this protocol.
    legacy_index=NearIndex(old['train']);legacy_hits=[]
    for row in old['validation']:
        if hit:=legacy_index.witness(row):legacy_hits.append({'validation_id':row['id'],'family':row['wording_family'],**hit})
    conflicts=[]
    for row in raw['train']:
        for candidate in row.get('candidate_medicines',[]):
            overlaps=[e for e in row['entities'] if e['label']!='MEDICINE' and e['start']<candidate['end'] and e['end']>candidate['start']]
            if overlaps:conflicts.append({'id':row['id'],'candidate':candidate,'overlapping_gold':overlaps})
    (REPORT/'near_duplicate_quarantine.json').write_text(json.dumps({'train':train_hits,'validation':val_hits,'fresh_before_freeze':fh_hits,'legacy_train_validation_witnesses':legacy_hits},ensure_ascii=False,indent=2)+'\n')
    (REPORT/'legacy_candidate_conflicts.json').write_text(json.dumps(conflicts,ensure_ascii=False,indent=2)+'\n')
    manifest={'version':4,'created_at_utc':datetime.now(timezone.utc).isoformat(),'source_checkpoint_sha256':sha(ROOT/'model_v3/tuned.safetensors'),
       'sources':{'v3_train_sha256':sha(ROOT/'data_v3/train.jsonl'),'v3_validation_sha256':sha(ROOT/'data_v3/validation.jsonl'),'supplement_generator_sha256':sha(BASE/'build.py'),'regenerated_supplement_sha256':sha(BASE/'generated_for_v4.jsonl')},
       'fresh_holdout_frozen':frozen,'fresh_holdout_frozen_sidecar_sha256':sha(frozen_file),
       'splits':{split:stats(rows,OUT/f'{split}.jsonl') for split,rows in allparts.items()},
       'additions':{'supplement_proposed':len(supplement),'supplement_accepted':sum(r['source']=='synthetic_supplement' for r in train_additions),'targeted_train_proposed':len(development['train']),'train_total_accepted':len(train_additions),'validation_proposed':len(development['validation']),'validation_accepted':len(val_additions)},
       'legacy_prefix_bytes_unchanged':True,'legacy_train_rows':len(raw['train']),'legacy_validation_rows':len(raw['validation']),
       'leakage_checks':{'normalized_exact_cross_split_duplicates':0,'normalized_exact_overlap_with_legacy_tests_and_regression':0,'wording_family_cross_split_overlap':0,'new_family_near_duplicate_witnesses_after_quarantine':0,
          'near_rule':'language-independent normalized exact text; same-language full-text token SequenceMatcher >=.90; slot-masked >=.84 or >=6 contiguous tokens covering>=45% of shorter wording; minimum6tokens and length ratio>=.65. Inverted token-bigram retrieval, up to30 strongest distinct candidates/channel; heuristic not semantic proof.',
          'quarantined_train_families':len({r['family'] for r in train_hits}),'quarantined_validation_families':len({r['family'] for r in val_hits}),'legacy_validation_rows_with_near_witness':len(legacy_hits),
          'legacy_limit':'Legacy near overlap retained unchanged; selection results on combined validation include inherited familiar families. Fresh holdout separately checked/frozen.'},
       'legacy_candidate_conflicts':{'rows':len({r['id'] for r in conflicts}),'candidates':len(conflicts),'raw_data_changed':False},
       'annotation_policy':'Only requested medicine target in action commands; full strength/form; complete wellness clauses; dates/times separate except inside wellness description; exclude connecting prepositions; Hindi बजे included as part of time; OUT_OF_SCOPE no actionable entities.',
       'speaker_limit':'No recordings or real-speaker IDs. Template and synthetic authoring families disjoint; no real speaker-generalization claim.',
       'regression_use':'Audited100commands are development-informed regression; never inserted or used in v4 epoch selection.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(manifest,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':prepare()
