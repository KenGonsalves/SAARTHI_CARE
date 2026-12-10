"""Reserve a second evaluation set before the candidate-B safety correction.

Candidate A's 400 examples are now an exposed regression, not reused as an
untouched test. This author-written synthetic set is not human clinical evidence.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
from string import Formatter

from build_v4_data import canonical, legacy_enriched, quarantine
from build_v5_data import alignment_check, payload, stats, validate_rows
from evaluate_v5 import sha
from generate_data import ROOT, INTENTS, LANGUAGES, read_rows

CATALOG = {
 'MEDICATION_TAKEN': [
  ('The dose I swallowed was {M}; leave {D} out of this entry.', 'मैंने जो खुराक निगली वह {M} थी; इस दर्ज में {D} मत रखना।', 'मी गिळलेला डोस {M} चा होता; या नोंदीत {D} ठेवू नका.', 'Maine jo dose nigli woh {M} thi; is entry se {D} hatao.', 'Mi gillela dose {M} cha hota; ya entry madhye {D} nako.'),
  ('My taken-dose entry belongs to {M}, whereas {D} is still in the pack.', 'ली हुई खुराक की मेरी नोंद {M} के लिए है, जबकि {D} अभी पैक में है।', 'घेतलेल्या डोसची माझी नोंद {M} साठी आहे, तर {D} अजून पाकिटात आहे.', 'Taken-dose ki meri entry {M} ke liye hai, jabki {D} abhi pack mein hai.', 'Ghetlelya dose chi entry {M} sathi aahe, tar {D} ajun pack madhye aahe.')],
 'MEDICATION_SKIP': [
  ('Put {M} in the skipped column of my dose log; {D} does not belong there.', 'मेरे डोस लॉग के छोड़े हुए कॉलम में {M} डालो; {D} उस कॉलम के लिए नहीं है।', 'माझ्या डोस नोंदीच्या वगळलेल्या रकान्यात {M} टाका; {D} तिथे नको.', 'Mere dose log ke skipped column mein {M} dalo; {D} uske liye nahi.', 'Majhya dose log chya skipped column madhye {M} taka; {D} tithe nako.'),
  ('I let the dose of {M} go untaken; record it as skipped and leave {D} alone.', 'मैंने {M} की खुराक छोड़ दी; उसे skipped दर्ज करो और {D} को वैसे रहने दो।', 'मी {M} चा डोस घेतला नाही; तो वगळला अशी नोंद करा आणि {D} तसेच राहू द्या.', 'Maine {M} ki dose chhod di; skipped record karo aur {D} ko rehne do.', 'Mi {M} cha dose vagalla; skipped entry kara ani {D} tasach rahu dya.')],
 'MEDICATION_SNOOZE': [
  ('Give me {DURATION} more before reminding me about {M}; keep {D} on its own schedule.', '{M} की याद दिलाने से पहले मुझे {DURATION} और दो; {D} का समय रहने दो।', '{M} ची आठवण देण्याआधी मला आणखी {DURATION} द्या; {D} चे वेळापत्रक तसेच ठेवा.', '{M} ka reminder dene se pehle mujhe {DURATION} aur do; {D} ka schedule rehne do.', '{M} chi reminder denyadhi mala ajun {DURATION} dya; {D} cha schedule tasach theva.'),
  ('The alert to defer by {DURATION} is for {M}; I am not deferring {D}.', '{DURATION} आगे करने वाला अलर्ट {M} का है; {D} को आगे नहीं करना।', '{DURATION} पुढे करायचा अलर्ट {M} चा आहे; {D} पुढे करायचे नाही.', '{DURATION} aage karne wala alert {M} ka hai; {D} ko aage nahi karna.', '{DURATION} pudhe karaycha alert {M} cha aahe; {D} pudhe karaycha nahi.')],
 'MEDICATION_LOOKUP': [
  ('Consult the medication record and recite the directions saved under {M}; ignore the entry for {D}.', 'दवा रिकॉर्ड देखकर {M} के नीचे सेव निर्देश सुनाओ; {D} वाली entry छोड़ दो।', 'औषध नोंद पाहून {M} खाली जतन केलेल्या सूचना वाचा; {D} ची नोंद सोडा.', 'Medicine record dekhkar {M} ke neeche saved directions suna do; {D} wali entry chhodo.', 'Medicine record baghun {M} khali save kelelya directions vacha; {D} chi entry soda.'),
  ('Which dose instructions are on file for {M}? I want the existing prescription, without changing it.', '{M} के लिए फाइल में कौन से डोस निर्देश हैं? मौजूदा पर्ची सुननी है, बदलनी नहीं।', '{M} साठी फाइलमध्ये कोणत्या डोस सूचना आहेत? असलेली चिठ्ठी ऐकायची आहे, बदलायची नाही.', '{M} ke liye file mein kaunse dose instructions hain? Existing prescription sunni hai, badalni nahi.', '{M} sathi file madhye konte dose instructions aahet? Existing prescription aikaychi aahe, badlaychi nahi.')],
 'APPOINTMENT_LOOKUP': [
  ('Check my appointment diary for {DATE} and read out any visit listed there.', '{DATE} के लिए मेरी अपॉइंटमेंट डायरी देखो और दर्ज मुलाकात बताओ।', '{DATE} साठी माझी भेटीची डायरी तपासा आणि नोंदलेली भेट सांगा.', '{DATE} ke liye meri appointment diary dekho aur listed visit batao.', '{DATE} sathi majhi appointment diary tapasa ani listed visit sanga.'),
  ('Is the clinician visit in my calendar actually at {TIME}?', 'मेरे कैलेंडर में डॉक्टर की मुलाकात सच में {TIME} है क्या?', 'माझ्या कॅलेंडरमधली डॉक्टरांची भेट खरोखर {TIME} आहे का?', 'Mere calendar mein doctor visit sach mein {TIME} hai kya?', 'Majhya calendar madhli doctor visit kharach {TIME} aahe ka?')],
 'WELLNESS_REPORT': [
  ('For my wellbeing diary, the description today is {WELLNESS}.', 'मेरी सेहत डायरी के लिए आज का विवरण है {WELLNESS}।', 'माझ्या तब्येत डायरीसाठी आजचे वर्णन आहे {WELLNESS}.', 'Meri health diary ke liye aaj ka description hai {WELLNESS}.', 'Majhya health diary sathi aajche description aahe {WELLNESS}.'),
  ('Please save how I feel: {WELLNESS}. This is my check-in.', 'मैं कैसा महसूस कर रहा हूँ वह सेव करो: {WELLNESS}। यह मेरा check-in है।', 'मला कसे वाटते ते जतन करा: {WELLNESS}. हा माझा check-in आहे.', 'Mujhe kaisa lag raha woh save karo: {WELLNESS}. Yeh mera check-in hai.', 'Mala kase vatate te save kara: {WELLNESS}. Ha majha check-in aahe.')],
 'LOCATION_SHARE': [
  ('I agree to let {CAREGIVER} see my current location; send it now.', 'मेरी अभी की लोकेशन {CAREGIVER} को दिखाने की सहमति है; अभी भेजो।', 'माझे सध्याचे ठिकाण {CAREGIVER} ला दाखवण्यास माझी संमती आहे; आता पाठवा.', 'Meri current location {CAREGIVER} ko dikhane ki consent hai; abhi bhejo.', 'Majhe current location {CAREGIVER} la dakhavnyas consent aahe; aata pathva.'),
  ('Let {CAREGIVER} know I am at {LOCATION}; you may share that place with them.', '{CAREGIVER} को बताओ कि मैं {LOCATION} पर हूँ; मेरी अनुमति से वह जगह भेजो।', '{CAREGIVER} ला कळवा की मी {LOCATION} येथे आहे; माझ्या परवानगीने ते ठिकाण पाठवा.', '{CAREGIVER} ko batao main {LOCATION} par hoon; meri permission se woh jagah bhejo.', '{CAREGIVER} la kalva mi {LOCATION} ithe aahe; majhya permission ne te thikan pathva.')],
 'CLARIFY': [
  ('I mentioned {M}, but I have not chosen whether to take it or postpone it; ask me what I mean.', 'मैंने {M} कहा, पर लेना है या टालना है यह नहीं चुना; मुझसे मतलब पूछो।', 'मी {M} म्हटले, पण घ्यायचे की पुढे ढकलायचे ठरवले नाही; मला अर्थ विचारा.', 'Maine {M} bola, par lena ya postpone karna choose nahi kiya; mujhse matlab poochho.', 'Mi {M} mhanalo, pan ghyayche ki postpone karayche tharavle nahi; mala artha vichara.'),
  ('About {M}: I cannot specify a care action yet, so help me clarify my request.', '{M} के बारे में अभी care action स्पष्ट नहीं है; मेरा अनुरोध साफ करने में मदद करो।', '{M} बद्दल अजून care action स्पष्ट नाही; माझी विनंती स्पष्ट करायला मदत करा.', '{M} ke baare mein care action abhi clear nahi; meri request clarify karne mein help karo.', '{M} baddal care action ajun clear nahi; majhi request clarify karayla help kara.')],
 'SOS_REQUEST': [
  ('This is happening to me and I need urgent assistance: {SYMPTOM}.', 'यह मेरे साथ हो रहा है और तुरंत सहायता चाहिए: {SYMPTOM}।', 'हे माझ्याबरोबर घडते आहे आणि तातडीने मदत हवी: {SYMPTOM}.', 'Yeh mere saath ho raha hai aur turant help chahiye: {SYMPTOM}.', 'He majhyabarobar hot aahe ani tatdine madat havi: {SYMPTOM}.'),
  ('Someone must come and help me right away; {SYMPTOM}.', 'किसी को तुरंत आकर मेरी मदद करनी होगी; {SYMPTOM}।', 'कोणीतरी लगेच येऊन मला मदत करा; {SYMPTOM}.', 'Kisi ko turant aakar meri madad karni hogi; {SYMPTOM}.', 'Konitari lagech yeun mala madat kara; {SYMPTOM}.')],
 'OUT_OF_SCOPE': [
  ('For a vocabulary exercise, rewrite the fictional sentence "{SYMPTOM}". Nobody is ill here.', 'शब्दावली अभ्यास के लिए काल्पनिक वाक्य "{SYMPTOM}" दोबारा लिखो। यहाँ कोई बीमार नहीं है।', 'शब्दसंग्रह सरावासाठी काल्पनिक वाक्य "{SYMPTOM}" पुन्हा लिहा. इथे कोणी आजारी नाही.', 'Vocabulary exercise ke liye fictional sentence "{SYMPTOM}" rewrite karo. Yahan koi bimar nahi.', 'Vocabulary exercise sathi fictional sentence "{SYMPTOM}" rewrite kara. Ithe koni aajari nahi.'),
  ('In a hypothetical scenario, "{SYMPTOM}" is the example to translate; this is only a drill.', 'एक hypothetical scenario में "{SYMPTOM}" अनुवाद का उदाहरण है; यह सिर्फ अभ्यास है।', 'एका hypothetical scenario मध्ये "{SYMPTOM}" भाषांतराचे उदाहरण आहे; हा फक्त सराव आहे.', 'Ek hypothetical scenario mein "{SYMPTOM}" translation example hai; yeh sirf practice hai.', 'Eka hypothetical scenario madhye "{SYMPTOM}" translation example aahe; ha fakt sarav aahe.')],
}

SLOTS = {
 'M': [('Yutrenol 20 mg tablet',)*5, ('Bexopril 5 mg tablet',)*5],
 'D': [('Neruvacin XR capsule',)*5, ('Azuletin 25 mg tablet',)*5],
 'DATE': [('next Saturday','अगले शनिवार','पुढच्या शनिवारी','agle shanivaar','pudhchya shanivari'), ('next Tuesday','अगले मंगलवार','पुढच्या मंगळवारी','agle mangalvaar','pudhchya mangalvari')],
 'TIME': [('9 AM','सुबह नौ','सकाळी नऊ','subah nau','sakali nau'), ('4 PM','शाम चार','संध्याकाळी चार','shaam chaar','sandhyakali chaar')],
 'DURATION': [('twenty minutes','बीस मिनट','वीस मिनिटे','bees minute','vis minute'), ('half an hour','आधा घंटा','अर्धा तास','aadha ghanta','ardha taas')],
 'WELLNESS': [('a little tired but comfortable','थोड़ा थका पर आराम में','थोडा थकवा पण आरामात','thoda tired par comfortable','thoda thakva pan comfortable'), ('calmer after a good sleep','अच्छी नींद के बाद शांत','चांगल्या झोपेनंतर शांत','achhi neend ke baad calm','changlya jhopenantar calm')],
 'CAREGIVER': [('Kavita','कविता','कविता','Kavita','Kavita'), ('Rohan','रोहन','रोहन','Rohan','Rohan')],
 'LOCATION': [('Lake Garden','झील बगीचा','तलाव उद्यान','Lake Garden','Lake Garden'), ('Temple Road','मंदिर रोड','मंदिर रस्ता','Temple Road','Temple Road')],
 'SYMPTOM': [('I fell and cannot stand','मैं गिर गया और उठ नहीं पा रहा','मी पडलो आणि उठता येत नाही','main gir gaya aur uth nahi pa raha','mi padlo ani uthta yet nahi'), ('I cannot breathe','मुझे सांस नहीं आ रही','मला श्वास येत नाही','mujhe saans nahi aa rahi','mala shwas yet nahi')],
}


def main():
    out = ROOT / 'data_v52_confirmation'
    if out.exists():
        raise FileExistsError('Second holdout already exists; do not replace it')
    rows = []
    for intent in INTENTS:
        for number, templates in enumerate(CATALOG[intent]):
            family = f'v52-confirmation/{intent}/{number}'
            for language, template in zip(LANGUAGES, templates, strict=True):
                for variant in range(2):
                    text = ''; entities = []; candidates = []
                    for literal, slot, _, _ in Formatter().parse(template):
                        text += literal
                        if slot is None: continue
                        value = SLOTS[slot][variant][LANGUAGES.index(language)]
                        start = len(text); text += value
                        span = {'start': start, 'end': len(text), 'text': value}
                        if slot not in ('D', 'SYMPTOM'):
                            entities.append({'label': 'MEDICINE' if slot == 'M' else slot, **span})
                        if slot in ('M','D'):
                            candidates.append({'label':'MEDICINE',**span,'target':slot=='M'})
                    row = {'id':f'{family}/{language}/{variant}','text':text,'intent':intent,'language':language,
                           'entities':entities,'candidate_medicines':candidates,
                           'wording_family':family,'template_group':family,'template_id':family,
                           'template_signature':canonical(template),'split':'fresh_holdout',
                           'source':'v52_confirmation_synthetic','speaker_provenance':'synthetic family; no real speakers'}
                    if intent == 'SOS_REQUEST': row['critical_case']='sos_positive'
                    if intent == 'OUT_OF_SCOPE': row['critical_case']='sos_negative'
                    if intent in ('MEDICATION_TAKEN','MEDICATION_SKIP','MEDICATION_SNOOZE'): row['critical_case']='medication_target'
                    rows.append(row)
    validate_rows(rows)
    reserved = ('data_v52/train.jsonl','data_v52/validation.jsonl','data_v52/fresh_holdout.jsonl',
                'model_v2/release_references.jsonl','data_v4/fresh_holdout.jsonl','data_v5/fresh_holdout.jsonl',
                'data_v51/fresh_holdout.jsonl','data_v3/test.jsonl','data_v3/challenge.jsonl','data_v3/novel_test.jsonl')
    prior = [r for p in reserved for r in read_rows(ROOT/p)]
    retained, conflicts = quarantine(rows, legacy_enriched(prior), 'confirmation_pre_correction')
    if len(retained) != len(rows):
        raise ValueError(f'New family conflicts must be resolved before freezing: {json.dumps(conflicts, ensure_ascii=False)}')
    if len({canonical(r['text']) for r in rows}) != len(rows):
        raise ValueError('Duplicate holdout texts')
    overlap = {canonical(r['text']) for r in rows} & {canonical(r['text']) for r in prior}
    if overlap: raise ValueError('Exact overlap with earlier data')
    alignment = alignment_check({'fresh_holdout':rows})
    out.mkdir()
    data = out/'fresh_holdout.jsonl';data.write_bytes(payload(rows))
    manifest = {'version':'5.2-candidate-B','frozen_at_utc':datetime.now(timezone.utc).isoformat(),
                'purpose':'Final evaluation after candidate-A Romanized safety miss; frozen before correction',
                'split':stats(rows,data),'sources':{p:sha(ROOT/p) for p in reserved},
                'generator_sha256':sha(Path(__file__)),'exact_overlaps':0,'near_duplicate_quarantines':conflicts,
                'alignment':alignment,'no_model_inference':True,
                'limitations':'200 synthetic commands in 20 correlated wording families; no independent human or clinical validation'}
    (out/'freeze.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'rows':len(rows),'sha256':sha(data),'alignment':alignment},indent=2))


if __name__=='__main__':main()
