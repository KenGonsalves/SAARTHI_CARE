"""Conservative source-coordinate repair for dates, times and split wellness spans."""
import re
from v3_decoding import ALLOWED

DATE = re.compile(r'(?<![\w\u0900-\u097f])(?:today|tomorrow|yesterday|(?:next|this)\s+(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|आज|कल|उद्या|परवा|परसों|सोमवारी|मंगळवारी|बुधवारी|गुरुवारी|शुक्रवारी|शनिवारी|रविवारी|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)(?![\w\u0900-\u097f])',re.I)
TIME = re.compile(r'(?<![\w\u0900-\u097f])(?:morning|afternoon|evening|noon|midnight|पहाटेच्या|सकाळी|दुपारी|संध्याकाळी|रात्री|सुबह|दोपहर|शाम)(?![\w\u0900-\u097f])',re.I)
TRAIL = re.compile(r'\s+(?:late|later|देरी|उशिरा|डालना|डालो|लिही|लिहा|नोंदवा|लिखो|करो|करा|असं|ऐसा)(?:\s.*)?$',re.I)
PREFIX = re.compile(r'^(?:at|on)\s+',re.I)
VAGUE_MEDICINE = re.compile(r'^(?:(?:which|what|that|this|some|a|the)\s+(?:pill|tablet|medicine)|(?:कोणती|कुठली|कौनसी|वह|यह)\s*(?:गोळी|गोली|दवा))$',re.I)


def overlaps(a,b):return min(a['end'],b['end'])>max(a['start'],b['start'])


def refine_entities(text: str, intent: str, entities: list[dict], recover_temporal=False) -> list[dict]:
    spans=[]
    for original in entities:
        entity=dict(original);value=entity['text'];label=entity['label']
        if label=='MEDICINE' and VAGUE_MEDICINE.fullmatch(value):continue
        if label in ('DURATION','WELLNESS'):
            end=TRAIL.search(value)
            if end:entity['end']=entity['start']+end.start()
        if label in ('TIME','DATE'):
            prefix=PREFIX.match(value)
            if prefix:entity['start']+=prefix.end()
        if entity['end']<=entity['start']:continue
        entity['text']=text[entity['start']:entity['end']];spans.append(entity)
    spans.sort(key=lambda e:(e['start'],e['end']))
    merged=[]
    for entity in spans:
        if merged and entity['label']==merged[-1]['label']=='WELLNESS' and re.fullmatch(r'\s+(?:(?:and|but|aur|ani|pan|par|और|पर|लेकिन|पण|आणि)\s+)?',text[merged[-1]['end']:entity['start']],re.I):
            merged[-1]['end']=entity['end'];merged[-1]['text']=text[merged[-1]['start']:entity['end']]
        else:merged.append(entity)
    if recover_temporal and intent in ('MEDICATION_TAKEN','MEDICATION_SKIP','MEDICATION_SNOOZE','MEDICATION_LOOKUP','APPOINTMENT_LOOKUP'):
        for label,pattern in (('DATE',DATE),('TIME',TIME)):
            for match in pattern.finditer(text):
                entity={'label':label,'start':match.start(),'end':match.end(),'text':match.group()}
                if not any(overlaps(entity,e) for e in merged):merged.append(entity)
    return sorted([e for e in merged if e['label'] in ALLOWED[intent]],key=lambda e:(e['start'],e['end']))
