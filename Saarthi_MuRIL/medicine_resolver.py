"""Source-preserving medicine resolution; lexical matches are proposals, never substitutions."""
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import re
import unicodedata

ROOT = Path(__file__).resolve().parent
MEDICAL_INTENTS = {'MEDICATION_TAKEN', 'MEDICATION_SKIP', 'MEDICATION_SNOOZE', 'MEDICATION_LOOKUP', 'CLARIFY'}
# Qualifiers are not drug identities. Keep condition aliases (e.g. BP ki goli)
# separate from these standalone dosage/frequency fragments.
NON_DRUG = re.compile(r'^(?:od|bd|tds|qid|sos|prn|daily|twice daily|subah shaam|subahshaam|morning|evening|pain|fever|help|taken|skip|stop|double|half tablet|one tablet|two tablets|आधी गोली|एक गोली|अर्धी गोळी|एक गोळी|सुबह शाम|सकाळ संध्याकाळ|tablet|goli|गोळी|गोली|mg|ml|dose|खुराक|डोस|\d+(?:\.\d+)?\s*(?:mg|ml|mcg|g))$', re.I)
TOKEN = r'[A-Za-z\u0900-\u097f][A-Za-z\u0900-\u097f-]{2,}'
MODIFIER = r'(?:XR|SR|CR|ER|Forte|Retard|Plus|Junior)'
STRENGTH = r'\d+(?:\.\d+)?\s*(?:mg|ml|mcg|एमजी|मिग्रॅ)'
FORM = r'(?:tablets?|capsules?|syrup|tab|गोळी|गोली|goli)'
SUFFIX = rf'(?:\s+{MODIFIER})?(?:\s+{STRENGTH})?(?:\s+{FORM})?'
RECOVER = re.compile(rf'(?<!\w)({TOKEN}(?:\s+{MODIFIER})?\s+(?:{STRENGTH}(?:\s+{FORM})?|{FORM}))(?!\w)', re.I)
CUE = re.compile(r'\b(?:take|took|taken|tablet|goli|khani|lena|medicine|dose|prescription|reminder|skip|stop|resume)\b|गोळी|गोली|औषध|दवा|पर्ची|घेत|ली', re.I)
DRUG_SUFFIX = re.compile(r'(?:mol|cin|lol|pril|statin|prazole|mycin)$', re.I)
# Stop a neural entity that has swallowed an action or instruction.
TRAILING = re.compile(r'\s+(?:taken|took|li|ghetli|OD|BD|TDS|before food|after food|घेतली|ली|बंद|आधीच|फक्त)(?:\s.*)?$', re.I)
NOT_NAME = {'half','one','two','double','my','the','this','that','which','other','its','not','a','an','please','read','consult','show','dose','आधी','एक','अर्धी','दोन','मेरी','माझी','दुसरी','for','from','what','which','my','not','do','does','should','is','can','have','no','now','before','after','with','without','already','action','comparison','pack','label','receipt','completed','existing','other','stored','record','instructions','read','consult','show','ignore','leave','tell','the','please','just','only','medicine','tablet','dose','stop','skip','taken','resume','double','give','let','open','one','keep','today'}


def normalize(value: str) -> str:
    """Case/spacing/punctuation normalization only; never remove strength digits."""
    return ''.join(c for c in unicodedata.normalize('NFKC', value).casefold() if c.isalnum() or unicodedata.category(c).startswith('M'))


def phonetic(value: str) -> str:
    value = normalize(value)
    for a, b in [('ph','f'),('kh','k'),('th','t'),('sh','s'),('ee','i'),('oo','u'),('aa','a')]:
        value = value.replace(a,b)
    return re.sub(r'(.)\1+', r'\1', value)


def levenshtein(a: str, b: str) -> int:
    previous = list(range(len(b)+1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(current[-1]+1, previous[j]+1, previous[j-1]+(x != y)))
        previous = current
    return previous[-1]


def similarity(a: str, b: str) -> float:
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.
    edit = 1 - levenshtein(a,b)/max(len(a),len(b))
    grams = lambda s: {s[i:i+2] for i in range(max(1,len(s)-1))}
    x,y = grams(a),grams(b)
    dice = 2*len(x&y)/max(1,len(x)+len(y))
    sound = 1-levenshtein(phonetic(a),phonetic(b))/max(len(phonetic(a)),len(phonetic(b)))
    return .60*edit + .20*dice + .20*sound


@dataclass(frozen=True)
class ResolverConfig:
    confirm_low: float = .72
    confident: float = .88
    ambiguity_margin: float = .06
    target_margin: float = .5

    def __post_init__(self):
        if not 0 < self.confirm_low < self.confident <= 1 or not 0 <= self.ambiguity_margin <= 1 or self.target_margin < 0:
            raise ValueError('Invalid resolver thresholds')


class MedicineResolver:
    def __init__(self, path: Path = ROOT/'resources/medicine_lexicon.json', config: ResolverConfig | None = None):
        self.config = config or ResolverConfig()
        path = Path(path)
        if path.suffix.lower() == '.csv':
            with path.open(newline='', encoding='utf-8') as stream:
                rows = [{**r, 'aliases':r.get('aliases','').split('|')} for r in csv.DictReader(stream)]
        else:
            rows = json.loads(path.read_text(encoding='utf-8'))['medicines']
        self.entries = {}
        self.aliases = {}
        self.surfaces = []
        for row in rows:
            name, identity = row['name'].strip(), row['id']
            if not name or not identity or identity in self.entries:
                raise ValueError('Medicine IDs and names must be nonempty and IDs unique')
            self.entries[identity] = name
            for alias in [name, *row.get('aliases',[])]:
                key = normalize(alias)
                if not key:
                    continue
                if key in self.aliases and self.aliases[key] != identity:
                    raise ValueError(f'Ambiguous lexicon alias: {alias}')
                self.aliases[key] = identity
                self.surfaces.append(alias)
        if not self.entries:
            raise ValueError('Empty medicine lexicon')

    def match(self, surface: str) -> dict:
        # Strip only explicit formulation qualifiers for the lookup key. Keep them
        # in source spans and never equate a brand with its active molecule.
        core = re.split(rf'\s+(?={MODIFIER}\b|{STRENGTH}|{FORM}\b)', surface, maxsplit=1, flags=re.I)[0]
        key = normalize(core)
        identity = self.aliases.get(key)
        if identity:
            return {'method':'exact', 'medicine_id':identity, 'canonical_name':self.entries[identity], 'score':1., 'confirmation_required':False}
        ranked = {}
        for alias, candidate in self.aliases.items():
            # Do not erase digits or match extremely short ambiguous words.
            if len(key) < 4 or re.findall(r'\d+',key) != re.findall(r'\d+',alias):
                continue
            ranked[candidate] = max(ranked.get(candidate,0.), similarity(key, alias))
        pairs = sorted(ranked.items(), key=lambda x:x[1], reverse=True)
        if not pairs or pairs[0][1] < self.config.confirm_low:
            return {'method':'unresolved', 'medicine_id':None, 'canonical_name':None, 'score':pairs[0][1] if pairs else 0., 'confirmation_required':True}
        identity, score = pairs[0]
        ambiguous = len(pairs)>1 and score-pairs[1][1] < self.config.ambiguity_margin
        return {'method':'fuzzy_ambiguous' if ambiguous else 'fuzzy',
                'medicine_id':None if ambiguous else identity,
                'canonical_name':None if ambiguous else self.entries[identity], 'score':score,
                'confirmation_required':ambiguous or score < self.config.confident,
                'candidates':[{'id':i,'score':s} for i,s in pairs[:3]]}

    def recover(self, text: str) -> list[dict]:
        spans = []
        def add(start, end):
            value = text[start:end]
            if value.split()[0].casefold() in NOT_NAME or NON_DRUG.fullmatch(value) or NON_DRUG.fullmatch(value.split()[0]):
                return
            spans.append({'label':'MEDICINE','start':start,'end':end,'text':value,'recovered':True})
        # Match complete multiword/hyphenated aliases first, longest source span wins.
        for surface in sorted(set(self.surfaces), key=len, reverse=True):
            parts = re.split(r'[\s-]+', surface)
            pattern = r'(?<!\w)' + r'[\s-]*'.join(re.escape(part) for part in parts) + r'(?!\w)'
            for match in re.finditer(pattern, text, re.I):
                tail = re.match(SUFFIX, text[match.end():], re.I)
                add(match.start(), match.end() + (len(tail.group()) if tail else 0))
        for match in RECOVER.finditer(text):
            add(match.start(1), match.end(1))
        for match in re.finditer(TOKEN, text):
            token = match.group()
            before = text[max(0,match.start()-35):match.start()]
            after = text[match.end():match.end()+35]
            adjacent = re.search(r'(?:take|took|skip|stop|resume)\s+$', before, re.I) or re.match(r'\s+(?:taken|took|khani|lena|ghetli|घेतली|ली)(?!\w)', after, re.I)
            if (normalize(token) in self.aliases or (token[0].isupper() or DRUG_SUFFIX.search(token)) and adjacent):
                end = match.end()
                suffix = re.match(SUFFIX, text[end:], re.I)
                end += len(suffix.group()) if suffix else 0
                add(match.start(), end)
        return spans

    def resolve(self, text: str, intent: str, entities: list[dict], role_score=None) -> dict:
        if intent not in MEDICAL_INTENTS:
            return {'entities':entities, 'medicine_resolution':[], 'requires_medicine_confirmation':False, 'rejected_medicine_spans':[]}
        other = [dict(e) for e in entities if e['label']!='MEDICINE']
        candidates, rejected = [], []
        for entity in entities:
            if entity['label']!='MEDICINE':
                continue
            item = dict(entity)
            found = TRAILING.search(item['text'])
            if found:
                item['end'] = item['start']+found.start(); item['text']=text[item['start']:item['end']]
            if not item['text'] or NON_DRUG.fullmatch(item['text']) or NON_DRUG.fullmatch(item['text'].split()[0]):
                rejected.append({**entity, 'reason':'NON_DRUG_QUALIFIER'})
            else:
                candidates.append(item)
        recovered = self.recover(text)
        # A structured name+strength+form may extend a truncated neural name.
        # Prefer a neural multiword alias when recovery is only a small substring.
        for item in recovered:
            overlaps = [c for c in candidates if min(c['end'],item['end'])>max(c['start'],item['start'])]
            if overlaps:
                old = overlaps[0]
                enclosing = all(item['start']<=e['start'] and item['end']>=e['end'] for e in overlaps)
                structured = self.match(item['text'])['method']=='exact' or RECOVER.fullmatch(item['text']) is not None
                if enclosing and structured or item['start']==old['start'] and item['end']>old['end']:
                    candidates = [e for e in candidates if e not in overlaps]
                    candidates.append(item)
            else:
                candidates.append(item)
        unique = {(e['start'],e['end']):e for e in candidates}
        candidates = list(unique.values())
        # Avoid nested heuristic candidates, keeping the longest source span.
        candidates = [e for e in candidates if not any(o is not e and o['start']<=e['start'] and o['end']>=e['end'] and o['end']-o['start']>e['end']-e['start'] for o in candidates)]
        scored = [(float(role_score(e)) if role_score else 0., e) for e in candidates]
        scored.sort(key=lambda x:x[0], reverse=True)
        ambiguity = len(scored)>1
        if len(scored)>1 and scored[0][0]-scored[1][0]>=self.config.target_margin:
            scored = scored[:1]; ambiguity=False
        resolutions=[]; chosen=[]
        for _, entity in scored:
            result=self.match(entity['text'])
            chosen.append({key:entity[key] for key in ('label','start','end','text')})
            resolutions.append({'source':{key:entity[key] for key in ('start','end','text')}, **result,
                                'recovered':bool(entity.get('recovered')), 'target_ambiguous':ambiguity})
        confirmation = ambiguity or bool(rejected) or any(r['confirmation_required'] or r['recovered'] for r in resolutions)
        return {'entities':sorted(other+chosen,key=lambda e:(e['start'],e['end'])), 'medicine_resolution':resolutions,
                'requires_medicine_confirmation':confirmation, 'rejected_medicine_spans':rejected}
