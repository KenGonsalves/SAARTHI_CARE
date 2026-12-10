"""Build reproducible, patient-free command data with exact character offsets."""
import argparse
from collections import Counter, defaultdict
import itertools
import json
from pathlib import Path
import random
from string import Formatter
import unicodedata

from challenge import challenge_rows

ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "test")
LANGUAGES = ("en", "hi", "mr", "hi-en", "mr-en")
INTENTS = (
    "MEDICATION_TAKEN", "MEDICATION_SKIP", "MEDICATION_SNOOZE", "APPOINTMENT_LOOKUP",
    "WELLNESS_REPORT", "LOCATION_SHARE", "SOS_REQUEST", "MEDICATION_LOOKUP", "CLARIFY",
    "OUT_OF_SCOPE",
)
ENTITY_TYPES = ("MEDICINE", "DATE", "TIME", "DURATION", "WELLNESS", "CAREGIVER", "LOCATION")
BIO = ("O",) + tuple(f"{prefix}-{label}" for label in ENTITY_TYPES for prefix in ("B", "I"))

# Groups of fictional medicine names are held out by split, including script variants.
MEDICINES = {
    "en": ("Velmora", "Novirel", "Orvixa", "Talunex", "Senovra", "Praxolin", "Viresta", "Morliven",
           "Kelvora", "Renvila", "Tremixa", "Belvora", "Dorinex", "Milveta"),
    "hi": ("वेलमोरा", "नोविरेल", "ऑर्विक्सा", "टैलुनेक्स", "सेनोव्रा", "प्रैक्सोलिन", "विरेस्टा", "मॉरलिवेन",
           "केलवोरा", "रेनविला", "ट्रेमिक्सा", "बेलवोरा", "डोरिनेक्स", "मिल्वेटा"),
    "mr": ("वेलमोरा", "नोविरेल", "ऑर्विक्सा", "टॅलुनेक्स", "सेनोव्रा", "प्रॅक्सोलिन", "विरेस्टा", "मॉरलिवेन",
           "केलवोरा", "रेनविला", "ट्रेमिक्सा", "बेलवोरा", "डोरिनेक्स", "मिल्वेटा"),
}
SLOT_VALUES = {
    "en": {
        "DATE": ("today", "tomorrow", "next Monday", "Wednesday", "12 December", "yesterday"),
        "TIME": ("8 AM", "six in the evening", "half past seven", "2 pm", "nine thirty", "noon"),
        "DURATION": ("five minutes", "10 minutes", "quarter of an hour", "twenty minutes", "half an hour", "one hour"),
        "WELLNESS": ("fine", "a bit tired", "better than yesterday", "dizzy", "unwell", "quite weak"),
        "CAREGIVER": ("Meena", "Anita", "Vikram", "Asha Rao", "Joseph", "Prakash"),
        "LOCATION": ("the main gate", "Green Park", "Sunrise Clinic", "Market Square", "the bus stand", "Shanti Nagar"),
    },
    "hi": {
        "DATE": ("आज", "कल", "सोमवार", "शुक्रवार", "१२ दिसंबर", "परसों"),
        "TIME": ("सुबह आठ", "दोपहर दो", "शाम छह", "रात नौ", "साढ़े सात", "पाँच"),
        "DURATION": ("पाँच मिनट", "दस मिनट", "पंद्रह मिनट", "बीस मिनट", "आधा घंटा", "एक घंटा"),
        "WELLNESS": ("ठीक", "थका हुआ", "पहले से बेहतर", "कमज़ोर", "बेचैन", "थोड़ा सुस्त"),
        "CAREGIVER": ("मीना", "अनिता", "विक्रम", "आशा राव", "जोसेफ", "प्रकाश"),
        "LOCATION": ("शांति नगर", "मुख्य द्वार", "सवेरा क्लिनिक", "बाज़ार चौक", "बस अड्डा", "गुलमोहर पार्क"),
    },
    "mr": {
        "DATE": ("आज", "उद्या", "सोमवार", "शुक्रवार", "१२ डिसेंबर", "परवा"),
        "TIME": ("सकाळी आठ", "दुपारी दोन", "संध्याकाळी सहा", "रात्री नऊ", "साडेसात", "पाच"),
        "DURATION": ("पाच मिनिटे", "दहा मिनिटे", "पंधरा मिनिटे", "वीस मिनिटे", "अर्धा तास", "एक तास"),
        "WELLNESS": ("बरं", "थकल्यासारखं", "पूर्वीपेक्षा बरं", "अस्वस्थ", "अशक्त", "प्रसन्न"),
        "CAREGIVER": ("मीना", "अनिता", "विक्रम", "आशा राव", "जोसेफ", "प्रकाश"),
        "LOCATION": ("शांती नगर", "मुख्य प्रवेशद्वार", "सवेरा दवाखाना", "गणेश चौक", "बस स्थानक", "गुलमोहर उद्यान"),
    },
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def canonical(text):
    normalized = unicodedata.normalize("NFC", text).casefold()
    letters = (character if unicodedata.category(character)[0] in "LMN" else " " for character in normalized)
    return " ".join("".join(letters).split())


def render(template, values):
    output = ""
    spans = []
    for literal, slot, _, _ in Formatter().parse(template):
        output += literal
        if slot is not None:
            value = values[slot]
            spans.append({"label": slot, "start": len(output), "end": len(output) + len(value), "text": value})
            output += value
    return output, spans


def slot_pool(language, slot, split):
    primary = language.split("-")[0]
    if slot == "MEDICINE":
        index = {"train": slice(0, 8), "validation": slice(8, 11), "test": slice(11, 14)}[split]
        values = MEDICINES[primary][index]
        return values + MEDICINES["en"][index] if "-" in language else values
    values = SLOT_VALUES[primary][slot]
    if "-" in language and slot not in ("WELLNESS", "LOCATION"):
        return tuple(dict.fromkeys(values + SLOT_VALUES["en"][slot]))
    return values


def validate(rows_by_split):
    seen = {}
    template_owners = {}
    for split, rows in rows_by_split.items():
        for row in rows:
            text = row["text"]
            normalized = canonical(text)
            if not normalized or normalized in seen:
                raise ValueError(f"Duplicate or empty utterance in {split}: {text!r}, {seen.get(normalized)}")
            seen[normalized] = split
            if row["language"] not in LANGUAGES or row["intent"] not in INTENTS:
                raise ValueError(f"Unexpected language or intent: {row}")
            previous_end = 0
            for entity in row["entities"]:
                start, end = entity["start"], entity["end"]
                if (not previous_end <= start < end <= len(text) or text[start:end] != entity["text"]
                        or entity["label"] not in ENTITY_TYPES):
                    raise ValueError(f"Invalid entity span: {row}")
                previous_end = end
            group = row.get("template_id")
            if group and template_owners.setdefault(group, split) != split:
                raise ValueError(f"Template leaks into {split}: {group}")


def create_dataset(output, seed, train_variants, heldout_variants):
    rng = random.Random(seed)
    catalog = {}
    for name in ("en", "hi", "mr"):
        catalog.update(json.loads((ROOT / f"templates_{name}.json").read_text(encoding="utf-8")))
    if set(catalog) != set(LANGUAGES):
        raise ValueError("Missing template language")
    challenge = sorted(challenge_rows(), key=lambda row: row["id"])
    rows_by_split = {split: [] for split in SPLITS}
    seen = {canonical(row["text"]) for row in challenge}
    template_owners = {}
    for language, intent in itertools.product(LANGUAGES, INTENTS):
        for split in SPLITS:
            templates = catalog[language][intent][split]
            for number, raw in enumerate(templates):
                template = unicodedata.normalize("NFC", raw.strip())
                signature = canonical(template)
                owner = (language, intent, split)
                if template_owners.setdefault(signature, owner) != owner:
                    raise ValueError(f"Template wording reused across groups: {template}")
                slots = tuple(dict.fromkeys(slot for _, slot, _, _ in Formatter().parse(template) if slot))
                if set(slots) - set(ENTITY_TYPES):
                    raise ValueError(f"Unknown placeholder in {template}")
                combinations = list(itertools.product(*(slot_pool(language, slot, split) for slot in slots)))
                rng.shuffle(combinations)
                limit = train_variants if split == "train" else heldout_variants
                template_id = f"{language}/{intent}/{split}/{number:02d}"
                count = 0
                for combination in combinations:
                    text, spans = render(template, dict(zip(slots, combination)))
                    dedupe_key = canonical(text)
                    if dedupe_key in seen:
                        continue
                    seen.add(dedupe_key)
                    rows_by_split[split].append({
                        "id": f"{template_id}/{count:02d}", "text": text, "language": language,
                        "intent": intent, "entities": spans, "template_id": template_id,
                        "source": "synthetic_template",
                    })
                    count += 1
                    if count == limit:
                        break
    for rows in rows_by_split.values():
        rng.shuffle(rows)
    rows_by_split["challenge"] = challenge
    validate(rows_by_split)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"seed": seed, "train_variants": train_variants, "heldout_variants": heldout_variants, "splits": {}}
    for split, rows in rows_by_split.items():
        write_rows(output / f"{split}.jsonl", rows)
        groups = defaultdict(Counter)
        for row in rows:
            groups[row["language"]][row["intent"]] += 1
        missing = [(lang, intent) for lang, intent in itertools.product(LANGUAGES, INTENTS) if not groups[lang][intent]]
        if split in SPLITS and missing:
            raise ValueError(f"{split} is missing language/intent groups: {missing}")
        manifest["splits"][split] = {
            "rows": len(rows), "by_language": dict(Counter(row["language"] for row in rows)),
            "by_intent": dict(Counter(row["intent"] for row in rows)),
            "by_language_and_intent": {lang: dict(counts) for lang, counts in groups.items()},
            "templates": len({row["template_id"] for row in rows if "template_id" in row}),
        }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print({split: values["rows"] for split, values in manifest["splits"].items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-variants", type=int, default=6)
    parser.add_argument("--heldout-variants", type=int, default=3)
    args = parser.parse_args()
    if min(args.train_variants, args.heldout_variants) < 1:
        parser.error("variant counts must be positive")
    create_dataset(args.output, args.seed, args.train_variants, args.heldout_variants)
