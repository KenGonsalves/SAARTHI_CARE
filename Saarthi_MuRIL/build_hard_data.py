"""Expand the original training split with new wording, names and distractors."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import random
from string import Formatter

from generate_data import ROOT, SLOT_VALUES, canonical, read_rows, render, validate, write_rows

TRAINABLE = ("train", "validation")
MED_STEMS = {
    "en": ("Fenvora", "Queldin", "Nelmiva", "Zaltrex", "Valnoor", "Briveta", "Ormelin", "Helurix",
           "Fintro", "Kelmora", "Tilvrex", "Lorvina", "Zephrel", "Veltan", "Silvexa", "Metola"),
    "hi": ("फेनवोरा", "क्वेल्डिन", "नेल्मिवा", "ज़ाल्ट्रेक्स", "वाल्नूर", "ब्रिवेटा", "ऑर्मेलिन", "हेलुरिक्स",
           "फिंट्रो", "केल्मोरा", "टिल्व्रेक्स", "लॉर्विना", "ज़ेफ्रेल", "वेल्टन", "सिल्वेक्सा", "मेटोला"),
    "mr": ("फेनव्होरा", "क्वेल्डिन", "नेल्मिवा", "झाल्ट्रेक्स", "वाल्नूर", "ब्रिव्हेटा", "ऑर्मेलिन", "हेल्युरिक्स",
           "फिंट्रो", "केल्मोरा", "टिल्व्रेक्स", "लॉर्विना", "झेफ्रेल", "वेल्टन", "सिल्वेक्सा", "मेटोला"),
}
EXTENDED = {
    "en": {
        "CARE_ROLE": ("my son", "my daughter", "my sister", "my husband", "my neighbour", "my eldest child",
                      "my brother", "my caregiver", "my daughter in law", "my grandson", "my wife", "my niece"),
        "MED_DESCRIPTION": ("my red tablet", "the breakfast tablet", "my blue pill", "the bedtime dose",
                            "the pill in the yellow strip", "my orange capsule", "the evening tablet",
                            "the lunchtime capsule", "my small pink tablet", "the afternoon pill"),
        "LOCATION": ("the west lobby", "the bus stop by the temple", "the building entrance", "the bakery",
                     "the waiting area", "the community garden", "Ward Three", "the lift lobby", "the market gate"),
        "TIME": ("last night", "in the early morning", "5 in the afternoon", "eleven fifteen", "this evening",
                 "just after lunch", "before breakfast", "at bedtime", "7:45", "07 30", "an hour ago", "6 this morning"),
        "DATE": ("the day after tomorrow", "this Sunday", "next Thursday", "the fifth of May", "day before yesterday"),
        "DURATION": ("another half hour", "fifteen minutes", "45 minutes", "half a minute", "2 minutes", "sixteen minutes",
                     "an hour and a half", "one and a half hours", "a few minutes", "30 seconds"),
        "WELLNESS": ("a little breathless", "less tired now", "good overall", "low on energy", "quite alright",
                      "stiff and tired", "a little off balance", "much more rested", "not too bad", "mildly nauseous",
                      "shaky", "a lot better", "under the weather", "sleepy and weak", "more comfortable"),
    },
    "hi": {
        "CARE_ROLE": ("मेरे बेटे", "मेरी बेटी", "मेरे बड़े भाई", "मेरी बहू", "मेरी बहन", "मेरे पोते",
                      "मेरे देखभालकर्ता", "मेरे पड़ोसी", "मेरी पोती", "मेरी पत्नी", "मेरे दामाद", "मेरे छोटे भाई"),
        "MED_DESCRIPTION": ("लाल गोली", "नीली दवा", "रात की खुराक", "पीली पट्टी वाली गोली", "सुबह वाली दवा",
                            "नाश्ते वाली गोली", "दोपहर की कैप्सूल", "छोटी सफेद गोली", "गुलाबी रंग की गोली"),
        "LOCATION": ("मंदिर के पास का बस अड्डा", "अस्पताल का मुख्य दरवाज़ा", "पश्चिम वाला गेट", "बड़ा बाज़ार",
                     "पार्क का प्रवेश द्वार", "सोसाइटी का दफ़्तर", "रेलवे स्टेशन", "सामुदायिक केंद्र", "पुराना चौक"),
        "TIME": ("शाम साढ़े आठ", "कल रात", "दोपहर सवा एक", "सवेरे छः", "भोर में", "सोने से पहले",
                 "नाश्ते के बाद", "सवेरे", "शाम", "रात", "सुबह साढ़े सात", "७ ४५"),
        "DATE": ("इस रविवार", "अगली गुरुवार", "महीने की पंद्रह तारीख", "बीते सोमवार", "उस दिन", "२ जून"),
        "DURATION": ("बाईस मिनट", "सत्रह मिनट", "दो मिनट", "पौन घंटा", "डेढ़ घंटा", "छह मिनट", "बारह मिनट",
                     "कुछ मिनट", "सात मिनट", "तीस सेकंड", "साढ़े तीन मिनट"),
        "WELLNESS": ("हल्का चक्कर", "कम थकान", "कुछ बेहतर", "बहुत थका हुआ", "बेहतर महसूस", "ऊर्जा कम",
                      "सामान्य", "थोड़ा चक्कर-सा", "ठीक नहीं", "बेचैनी", "घबराहट", "दुबला नहीं बस कमज़ोर",
                      "सुस्त", "पहले से कमज़ोर", "सुबह से भारीपन"),
    },
    "mr": {
        "CARE_ROLE": ("माझ्या मुलाला", "माझ्या मुलीला", "माझ्या बहिणीला", "माझ्या भावाला", "माझ्या सुनेला",
                      "माझ्या नातवाला", "माझ्या नातीला", "माझ्या काळजीवाहकाला", "माझ्या बायकोला", "माझ्या शेजाऱ्याला"),
        "MED_DESCRIPTION": ("निळी गोळी", "रात्रीची गोळी", "लाल गोळी", "पिवळ्या पट्टीतली गोळी", "दुपारची कॅप्सूल",
                            "सकाळची गोळी", "पांढरी छोटी गोळी", "गुलाबी रंगाची गोळी", "नाश्त्यानंतरची गोळी"),
        "LOCATION": ("मंदिराजवळचा बसथांबा", "इमारतीचं मुख्य फाटक", "दवाखान्याचा पाठीमागचा दरवाजा",
                     "स्टेशन चौक", "मोठं उद्यान", "वाचनालयाची पायरी", "पहिल्या मजल्यावरचं कार्यालय", "सहकार चौक"),
        "TIME": ("रात्री", "सकाळी", "काल संध्याकाळी", "दुपारची", "सकाळी साडेसात", "संध्याकाळी सव्वासहा",
                 "झोपायच्या आधी", "पहाटे", "नाश्ता झाल्यावर", "दुपारी पावणेदोन", "७ ४५"),
        "DATE": ("या रविवारी", "पुढच्या गुरुवारी", "महिन्याची पंधरा तारीख", "मागच्या बुधवारी", "२ जून"),
        "DURATION": ("बारा मिनिटे", "पाऊण तास", "दीड तास", "दोन मिनिटे", "सतरा मिनिटे", "सात मिनिटे",
                     "काही मिनिटे", "तीस सेकंद", "वीस मिनिटांपेक्षा थोडा जास्त वेळ"),
        "WELLNESS": ("थोडी चक्कर येतेय", "दमल्यासारखं", "बरंच बरं", "जरा अशक्त", "मन अस्वस्थ",
                     "खूप थकल्यासारखं", "आज कमी त्रास", "पूर्वीपेक्षा सुधारणा", "उत्साही", "हलकी मळमळ",
                     "डोकं जड", "थोडी बेचैनी", "चांगलं", "निस्तेज"),
    },
}
SUFFIXES = {
    "en": ("", " Plus", " XR", " 20", " B", " A", " 5 mg", " Junior", " Oral", " Max", " Forte", "-D", " Q 10"),
    "hi": ("", " प्लस", " एक्सआर", " २०", " बी", " ए", " ५ एमजी", " जूनियर", " ओरल", " मैक्स", " फोर्ट", "-डी"),
    "mr": ("", " प्लस", " एक्सआर", " २०", " बी", " ए", " ५ एमजी", " ज्युनियर", " ओरल", " मॅक्स", " फोर्ट", "-डी"),
}
ROMAN = {
    "hi-en": {"TIME": ("subah", "raat ko", "shaam saat", "kal subah", "aaj dopahar"),
              "DURATION": ("das minute", "aadha ghanta", "bees minute"),
              "WELLNESS": ("theek nahi", "thoda tired", "chakkar jaisa")},
    "mr-en": {"TIME": ("sakali", "ratri", "sandhyakali saha", "aaj dupari"),
              "DURATION": ("daha minute", "ardha taas", "vis minute"),
              "WELLNESS": ("bara vatatay", "thoda tired", "ashakta")},
}
ALIASES = {"CARE_ROLE": "CAREGIVER", "MED_DESCRIPTION": "MEDICINE"}


def forms(language, split):
    idx = slice(0, 12) if split == "train" else slice(12, None)
    primary = language.split("-")[0]
    languages = (primary, "en") if primary != language else (primary,)
    return [(stem, suffix) for lang in languages for stem, suffix in
            itertools.product(MED_STEMS[lang][idx], SUFFIXES[lang])]


def draw(template, language, split, rng):
    slots = tuple(dict.fromkeys(slot for _, slot, _, _ in Formatter().parse(template) if slot))
    primary = language.split("-")[0]
    values = {}
    if "MEDICINE" in slots or "DISTRACTOR_MEDICINE" in slots:
        names = forms(language, split)
        stem, suffix = rng.choice(names)
        values["MEDICINE"] = stem + suffix
        alternatives = [variant for variant in names if variant != (stem, suffix)]
        if rng.random() < 0.48:
            alternatives = [variant for variant in alternatives if variant[0] == stem]
        name, ending = rng.choice(alternatives)
        values["DISTRACTOR_MEDICINE"] = name + ending
    for slot in slots:
        if slot in values:
            continue
        choices = EXTENDED[primary].get(slot, ())
        choices += SLOT_VALUES[primary].get(slot, ())
        choices += ROMAN.get(language, {}).get(slot, ())
        if not choices:
            raise ValueError(f"Unsupported placeholder {slot}.")
        values[slot] = rng.choice(choices)
    text, spans = render(template, values)
    spans = [dict(entity, label=ALIASES.get(entity["label"], entity["label"])) for entity in spans
             if entity["label"] != "DISTRACTOR_MEDICINE"]
    return text, spans


def build(original, output, seed):
    rng = random.Random(seed)
    rows = {split: read_rows(original / f"{split}.jsonl") for split in ("train", "validation", "test", "challenge")}
    present = {canonical(item["text"]) for examples in rows.values() for item in examples}
    augmented = Counter()
    for lang in ("en", "hi", "mr"):
        for tier, limit in (("templates", 3), ("hard", 7)):
            catalog = json.loads((ROOT / f"{tier}_{lang}.json").read_text(encoding="utf-8"))
            for language, intents in catalog.items():
                for intent, splits in intents.items():
                    for split in TRAINABLE:
                        for template_index, template in enumerate(splits.get(split, [])):
                            if tier == "templates" and "{" not in template:
                                continue
                            signature = hashlib.sha256(canonical(template).encode()).hexdigest()[:16]
                            group = f"v2/{tier}/{language}/{intent}/{signature}"
                            count = 0
                            for _ in range(limit * 4):
                                text, entities = draw(template, language, split, rng)
                                key = canonical(text)
                                if key in present:
                                    continue
                                present.add(key)
                                rows[split].append({
                                    "id": f"{group}/{template_index:02d}/{count:02d}", "text": text, "language": language,
                                    "intent": intent, "entities": entities, "template_id": group,
                                    "source": "synthetic_hard" if tier == "hard" else "synthetic_lexical",
                                })
                                augmented[split] += 1
                                count += 1
                                if count == (limit if split == "train" else min(4, limit)):
                                    break
    validate(rows)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "splits": {}, "augmentation_rows": dict(augmented)}
    for split, values in rows.items():
        if split in TRAINABLE:
            rng.shuffle(values)
        write_rows(output / f"{split}.jsonl", values)
        manifest["splits"][split] = {
            "rows": len(values), "by_language": dict(Counter(row["language"] for row in values)),
            "by_intent": dict(Counter(row["intent"] for row in values)),
            "by_source": dict(Counter(row.get("source", "hand_authored") for row in values)),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print({split: values["rows"] for split, values in manifest["splits"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "data_v2")
    parser.add_argument("--seed", type=int, default=57)
    args = parser.parse_args()
    build(args.original, args.output, args.seed)
