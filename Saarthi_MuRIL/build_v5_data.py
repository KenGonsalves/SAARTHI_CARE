"""Prepare grouped v5 augmentation without changing v4 data or old regressions.

No model predictions are loaded or generated. All contrasts, translations, noise
variants and reversed medicine pairs remain within their owning wording family.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from string import Formatter

from build_v4_data import NearIndex, legacy_enriched, quarantine
from generate_data import ENTITY_TYPES, INTENTS, ROOT, canonical, read_rows
from v5_catalog import CONTRASTS, EMERGENCY_TEMPLATES, LANGUAGES, MEDICATION_TEMPLATES, SYMPTOMS

DATA = ROOT / 'data_v5'
REPORT = ROOT / 'reports/v5_data'
PROFILES = ('clean', 'phonetic', 'dropped_postpositions', 'spacing')
MAIN = {'M': 'MEDICINE', 'DURATION': 'DURATION'}
AUXILIARY = {'ACTION': 'ACTION', 'DOSAGE': 'DOSAGE', 'FREQUENCY': 'FREQUENCY', 'FOOD': 'FREQUENCY'}
RESERVED_FILES = ('model_v2/release_references.jsonl', 'data_v4/fresh_holdout.jsonl',
                  'data_v3/test.jsonl', 'data_v3/challenge.jsonl', 'data_v3/novel_test.jsonl',
                  'data_v2/test.jsonl')
MEDICINES = {
 'train': ('Tenvurin', 'Praxevon', 'Lumserin', 'Braxolia', 'Quenvaril', 'Fosverin', 'Neruvax', 'Zelmarin'),
 'validation': ('Vorquilin', 'Qasmerol', 'Telnuvin', 'Moxveril'),
 'fresh_holdout': ('Jevrulon', 'Karsuvin', 'Wenvorin', 'Xelqorin'),
}
NATIVE_MEDICINES = {
 'train': ('टेनवुरिन', 'प्रॅक्सेवॉन', 'लुमसेरिन', 'ब्रॅक्सोलिया', 'क्वेनवरिल', 'फॉसवेरिन', 'नेरुवॅक्स', 'झेलमरिन'),
 'validation': ('वॉरक्विलिन', 'कॅसमेरॉल', 'टेलनुविन', 'मॉक्सवेरिल'),
 'fresh_holdout': ('जेवरुलॉन', 'कार्सुविन', 'वेनवोरिन', 'क्सेलक्वोरिन'),
}
STRENGTH = re.compile(r'(?<!\w)\d+(?:\.\d+)?\s*(?:mg|ml|mcg|एमजी|मिग्रॅ)(?!\w)', re.I)
NOISE_SUBSTITUTIONS = {
 'please': 'pls', 'breathing': 'breething', 'severe': 'seveer', 'cannot': 'cant',
 'help': 'halp', 'medicine': 'medicin', 'tablet': 'tablit', 'nahi': 'nai',
 'nahin': 'nai', 'saans': 'sans', 'theek': 'thik', 'madad': 'mdad',
 'chahiye': 'chaiye', 'ghetli': 'ghetlee', 'shwas': 'swas', 'madat': 'mdt',
 'aata': 'ata', 'aatta': 'atta', 'sangtoy': 'sangtoi',
 'साँस': 'सांस', 'चाहिए': 'चाहिये', 'आत्ता': 'आता', 'घेतली': 'घेतलि',
}


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def noisy(fragment: str, profile: str) -> str:
    """Local edits preserve annotation boundaries; no negation is ever dropped."""
    if profile == 'phonetic':
        for old, new in NOISE_SUBSTITUTIONS.items():
            fragment = re.sub(r'(?<!\w)' + re.escape(old) + r'(?!\w)', new, fragment, flags=re.I)
    elif profile == 'dropped_postpositions':
        fragment = re.sub(r'(?<!\w)(?:ke|ko|mein|madhye|sathi|को|में|साठी|च्या|ची)(?!\w)\s*', '', fragment)
    elif profile == 'spacing':
        fragment = re.sub(r'(\d)\s+(mg|ml|mcg)\b', r'\1\2', fragment, flags=re.I)
        for old, new in [('subah shaam', 'subahshaam'), ('right now', 'rightnow'),
                         ('abhi', 'ab hi'), ('Please', 'Pl ease'), ('कृपया', 'कृ पया'),
                         ('मदत बोलवा', 'मदतबोलवा'), ('aata', 'aa ta'), ('atta', 'at ta')]:
            fragment = fragment.replace(old, new)
    elif profile != 'clean':
        raise ValueError(f'Unknown noise profile: {profile}')
    return fragment


def render(template: str, values: dict, intent: str, noise: str = 'clean'):
    """Render exact original offsets, keeping auxiliary spans out of NER labels."""
    text = ''; entities = []; candidates = []; verification = []
    for literal, slot, _, _ in Formatter().parse(template):
        text += noisy(literal, noise)
        if slot is None:
            continue
        value = noisy(values[slot], noise)
        start = len(text); text += value
        span = {'start': start, 'end': len(text), 'text': value}
        if slot in MAIN:
            entities.append({'label': MAIN[slot], **span})
        if slot in ('M', 'D'):
            candidates.append({'label': 'MEDICINE', **span, 'target': slot == 'M'})
        if slot in AUXILIARY:
            verification.append({'label': AUXILIARY[slot], **span})
        if slot == 'M':
            for match in STRENGTH.finditer(value):
                verification.append({'label': 'DOSAGE', 'start': start + match.start(),
                                     'end': start + match.end(), 'text': match.group()})
    if intent == 'OUT_OF_SCOPE':
        entities = []; candidates = []
    return text, entities, candidates, sorted(verification, key=lambda s: (s['start'], s['end']))


def medication_values(split: str, language: str, variant: int, intent: str) -> dict:
    native = language in ('hi', 'mr')
    names = NATIVE_MEDICINES[split] if native else MEDICINES[split]
    pair_index = (variant // 2 * 2) % len(names)
    pair = (names[pair_index], names[(pair_index + 1) % len(names)])
    if variant % 2:
        pair = pair[::-1]
    suffixes = (' 500 mg tablet', ' XR capsule', ' 5 ml syrup', ' Retard 20 mg')
    suffix = suffixes[(variant // 2) % len(suffixes)]
    target, distractor = (name + suffix for name in pair)
    column = LANGUAGES.index(language)
    taken = ('taken', 'ली', 'घेतली', 'li', 'ghetli')
    skipped = ('skipped', 'छोड़ी', 'वगळली', 'chhodi', 'vagalli')
    snooze = ('snooze', 'टालो', 'पुढे ढकला', 'taalo', 'pudhe dhakla')
    changes = (
        ('stop', 'बंद', 'बंद', 'band', 'band'),
        ('resume', 'फिर शुरू', 'पुन्हा सुरू', 'phir shuru', 'punha suru'),
        ('skip', 'छोड़', 'वगळा', 'chhod', 'vagala'),
        ('double', 'दोगुनी', 'दुप्पट', 'dugni', 'duppat'),
    )
    action = (taken if intent == 'MEDICATION_TAKEN' else skipped if intent == 'MEDICATION_SKIP'
              else snooze if intent == 'MEDICATION_SNOOZE' else changes[(variant // 2) % 4])[column]
    dosages = ('half tablet', 'one tablet', 'double dose', '5 ml')
    native_dosages = {'hi': ('आधी गोली', 'एक गोली', 'दोगुनी खुराक', '5 ml'),
                      'mr': ('अर्धी गोळी', 'एक गोळी', 'दुप्पट डोस', '5 ml')}
    frequency = ('OD', 'BD', 'TDS', 'subah shaam')[(variant // 2) % 4]
    if variant % 4 == 3 and native:
        frequency = 'सुबह शाम' if language == 'hi' else 'सकाळ संध्याकाळ'
    food = (('before food', 'खाने से पहले', 'जेवणाआधी', 'khane se pehle', 'jevan aadhi')
            if variant % 2 == 0 else ('after food', 'खाने के बाद', 'जेवणानंतर', 'khane ke baad', 'jevan nantar'))[column]
    return {'M': target, 'D': distractor, 'ACTION': action,
            'DOSAGE': (native_dosages[language] if native else dosages)[(variant // 2) % 4],
            'FREQUENCY': frequency, 'FOOD': food, 'DURATION': ('eleven minutes', 'ग्यारह मिनट', 'अकरा मिनिटे', 'gyarah minute', 'akra minute')[column]}


def make_row(split, family, language, intent, template, values, variant, noise, phenomenon, contrast=None):
    text, entities, candidates, verification = render(template, values, intent, noise)
    # Keep concrete symptom wording in structure: emergency semantics are not a slot to erase.
    signature_template = template.replace('{SYMPTOM}', values.get('SYMPTOM', ''))
    signature_template = ''.join(literal + (' ' + MAIN.get(slot, AUXILIARY.get(slot, 'MEDICINE' if slot == 'D' else slot)) + ' ' if slot else '')
                                 for literal, slot, _, _ in Formatter().parse(signature_template))
    row = {'id': f'{family}/{language}/{contrast or "med"}/{variant:02d}/{noise}',
           'text': text, 'language': language, 'intent': intent, 'entities': entities,
           'candidate_medicines': candidates, 'verification_entities': verification,
           'wording_family': family, 'template_group': family, 'template_id': family,
           'template_signature': canonical(signature_template), 'source': 'v5_grouped_synthetic',
           'phenomenon': phenomenon, 'noise': noise, 'split': split,
           'synthetic_profile_id': family, 'speaker_provenance': 'synthetic wording family; no recorded speaker'}
    if contrast:
        row['contrast'] = contrast
        row['critical_case'] = 'sos_positive' if intent == 'SOS_REQUEST' else 'sos_negative'
    elif intent in ('MEDICATION_TAKEN', 'MEDICATION_SKIP', 'MEDICATION_SNOOZE'):
        row['critical_case'] = 'medication_target'
    return row


def generate_additions(split: str) -> list[dict]:
    profiles = PROFILES if split == 'train' else PROFILES[:3] if split == 'validation' else ('clean',)
    rows = []
    for number, expressions in enumerate(SYMPTOMS[split]):
        family = f'v5/{split}/emergency_{number:02d}'
        for language, expression in zip(LANGUAGES, expressions, strict=True):
            for contrast in CONTRASTS:
                intent = 'SOS_REQUEST' if contrast in ('current_self', 'current_third_party') else 'OUT_OF_SCOPE'
                template = EMERGENCY_TEMPLATES[split][contrast][LANGUAGES.index(language)]
                for noise in profiles:
                    rows.append(make_row(split, family, language, intent, template, {'SYMPTOM': expression},
                                         0, noise, 'emergency_contrast', contrast))
    variants = 16 if split == 'train' else 8 if split == 'validation' else 4
    for number, (intent, phenomenon, translations) in enumerate(MEDICATION_TEMPLATES[split]):
        family = f'v5/{split}/medication_{number:02d}'
        for language, template in zip(LANGUAGES, translations, strict=True):
            for variant in range(variants):
                for noise in profiles:
                    rows.append(make_row(split, family, language, intent, template,
                                         medication_values(split, language, variant, intent), variant, noise, phenomenon))
    unique = {}
    for row in rows:
        key = canonical(row['text'])
        if key not in unique:
            unique[key] = row
        elif unique[key]['wording_family'] != row['wording_family']:
            raise ValueError('Duplicate text crosses proposed families')
    return list(unique.values())


def validate_rows(rows: list[dict]) -> None:
    ids = set()
    for row in rows:
        if row['id'] in ids or row['intent'] not in INTENTS:
            raise ValueError('Invalid ID or intent')
        ids.add(row['id'])
        for field in ('entities', 'verification_entities', 'candidate_medicines'):
            spans = row.get(field, [])
            previous = 0
            for span in sorted(spans, key=lambda s: (s['start'], s['end'])):
                if not (0 <= span['start'] < span['end'] <= len(row['text'])):
                    raise ValueError(f'Invalid offset: {row["id"]}')
                if row['text'][span['start']:span['end']] != span['text']:
                    raise ValueError(f'Offset text mismatch: {row["id"]}')
                allowed = {'ACTION', 'DOSAGE', 'FREQUENCY'} if field == 'verification_entities' else ENTITY_TYPES
                if span['label'] not in allowed or span['start'] < previous:
                    raise ValueError(f'Overlapping or unknown {field} span: {row["id"]}')
                previous = span['end']


def verify_isolation(parts: dict[str, list[dict]], reserved: list[dict]) -> dict:
    groups = {}; texts = {}; ids = set(); reserved_text = {canonical(r['text']) for r in reserved}
    for split, rows in parts.items():
        for row in rows:
            if row['id'] in ids:
                raise ValueError('ID crosses splits')
            ids.add(row['id'])
            family = row.get('wording_family', row.get('template_group'))
            if family and groups.setdefault(family, split) != split:
                raise ValueError('Wording family crosses splits')
            key = canonical(row['text'])
            if texts.setdefault(key, split) != split:
                raise ValueError('Exact normalized text crosses splits')
            if key in reserved_text:
                raise ValueError('Text overlaps a reserved regression')
    return {'normalized_exact_cross_split_duplicates': 0, 'normalized_exact_reserved_overlaps': 0,
            'cross_split_wording_families': 0}


def payload(rows):
    return ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()


def stats(rows, path):
    return {'rows': len(rows), 'sha256': digest(path),
            'by_language': dict(Counter(r['language'] for r in rows)),
            'by_intent': dict(Counter(r['intent'] for r in rows)),
            'wording_families': len({r.get('wording_family', r.get('template_group', r['id'])) for r in rows}),
            'critical_denominators': dict(Counter(r['critical_case'] for r in rows if r.get('critical_case')))}


def alignment_check(parts):
    from transformers import AutoTokenizer
    from train import REVISION, encode
    tokenizer = AutoTokenizer.from_pretrained('google/muril-base-cased', revision=REVISION, use_fast=True)
    report = {}
    for split, rows in parts.items():
        features = encode(tokenizer, rows, 128)
        aux_count = 0
        for feature in features:
            offsets = feature['offsets']; row = feature['row']
            for field in ('verification_entities', 'candidate_medicines'):
                for span in row.get(field, []):
                    inside = [(a, b) for a, b in offsets if b > a and a < span['end'] and b > span['start']]
                    if not inside or inside[0][0] != span['start'] or inside[-1][1] != span['end']:
                        raise ValueError(f'Token alignment failed: {row["id"]}: {span}')
                    aux_count += field == 'verification_entities'
        report[split] = {'rows': len(rows), 'max_tokens': max((len(f['ids']) for f in features), default=0),
                         'auxiliary_spans': aux_count, 'alignment_errors': 0}
    return report


def prepare() -> dict:
    DATA.mkdir(exist_ok=True); REPORT.mkdir(parents=True, exist_ok=True)
    if (DATA / 'manifest.json').exists():
        raise ValueError('V5 data are already finalized; refusing to overwrite the manifest')
    raw = {s: read_rows(ROOT / 'data_v4' / f'{s}.jsonl') for s in ('train', 'validation')}
    old = {s: legacy_enriched(rows) for s, rows in raw.items()}
    reserved = [row for name in RESERVED_FILES for row in legacy_enriched(read_rows(ROOT / name))]
    # A separate authored holdout is selected and bound before any tuning exists.
    proposed = {s: generate_additions(s) for s in ('train', 'validation', 'fresh_holdout')}
    for rows in proposed.values(): validate_rows(rows)
    fresh, fresh_hits = quarantine(proposed['fresh_holdout'], old['train'] + old['validation'] + reserved, 'fresh_pre_freeze')
    if len({r['wording_family'] for r in fresh}) < 5:
        raise ValueError('Too few fresh wording families after quarantine')
    fresh_path = DATA / 'fresh_holdout.jsonl'
    if fresh_path.exists() and fresh_path.read_bytes() != payload(fresh):
        raise ValueError('Refusing to mutate previously frozen v5 holdout')
    fresh_path.write_bytes(payload(fresh))
    freeze_path = DATA / 'fresh_holdout_frozen.json'
    freeze = {'path': 'data_v5/fresh_holdout.jsonl', 'sha256': digest(fresh_path), 'rows': len(fresh),
              'families': len({r['wording_family'] for r in fresh}), 'frozen_at_utc': datetime.now(timezone.utc).isoformat(),
              'catalog_sha256': digest(ROOT / 'v5_catalog.py'),
              'selection_use': 'final evaluation only; no checkpoint or threshold selection',
              'authoring_limit': 'synthetic developer-authored examples; no real speakers or independent clinical annotation',
              'source': 'separate split-owned wording families, not mutations of the 100/280 regressions'}
    if freeze_path.exists():
        existing = json.loads(freeze_path.read_text())
        if existing['sha256'] != freeze['sha256']: raise ValueError('Freeze mismatch')
        freeze = existing
    else:
        freeze_path.write_text(json.dumps(freeze, ensure_ascii=False, indent=2) + '\n')
    train_add, train_hits = quarantine(proposed['train'], old['validation'] + reserved + fresh, 'train_additions')
    val_add, val_hits = quarantine(proposed['validation'], old['train'] + train_add + reserved + fresh, 'validation_additions')
    train_add, more_hits = quarantine(train_add, val_add, 'train_vs_validation')
    train_hits += more_hits
    if not train_add or not val_add: raise ValueError('Quarantine removed an entire development split')
    parts = {'train': raw['train'] + train_add, 'validation': raw['validation'] + val_add, 'fresh_holdout': fresh}
    isolation = verify_isolation(parts, reserved)
    alignment = alignment_check({'train_additions': train_add, 'validation_additions': val_add, 'fresh_holdout': fresh})
    for split, added in (('train', train_add), ('validation', val_add)):
        (DATA / f'{split}.jsonl').write_bytes((ROOT / 'data_v4' / f'{split}.jsonl').read_bytes() + payload(added))
        (DATA / f'{split}_additions.jsonl').write_bytes(payload(added))
    near = {'fresh_before_freeze': fresh_hits, 'train': train_hits, 'validation': val_hits}
    (REPORT / 'near_duplicate_quarantine.json').write_text(json.dumps(near, ensure_ascii=False, indent=2) + '\n')
    (REPORT / 'tokenizer_alignment.json').write_text(json.dumps(alignment, indent=2) + '\n')
    manifest = {
        'version': 5, 'source_checkpoint_sha256': digest(ROOT / 'model_v4/tuned.safetensors'),
        'sources': {name: digest(ROOT / name) for name in ('data_v4/train.jsonl', 'data_v4/validation.jsonl', *RESERVED_FILES)},
        'splits': {split: stats(rows, DATA / f'{split}.jsonl') for split, rows in parts.items()},
        'fresh_holdout_frozen': freeze, 'fresh_holdout_frozen_sidecar_sha256': digest(freeze_path),
        'legacy_prefix_bytes_unchanged': True,
        'additions': {s: {'proposed': len(proposed[s]), 'accepted': len(added),
                          'families': len({r['wording_family'] for r in added}),
                          'by_phenomenon': dict(Counter(r['phenomenon'] for r in added)),
                          'by_noise': dict(Counter(r['noise'] for r in added))}
                      for s, added in (('train', train_add), ('validation', val_add), ('fresh_holdout', fresh))},
        'leakage_checks': {**isolation, 'new_family_near_duplicate_witnesses_after_quarantine': 0,
            'near_rule': 'v4 NearIndex lexical/slot-masked indexed heuristic; up to30 distinct candidates/channel; not proof of semantic independence',
            'all_translations_contrasts_noise_and_reversed_pairs_grouped': True},
        'annotation_policy': 'Existing7 NER labels unchanged; requested drug target only. All new regimen-change advice is CLARIFY, never dose confirmation. ACTION/DOSAGE/FREQUENCY are separate verification_entities with source offsets; food timing is FREQUENCY. Empty auxiliary lists mean labeled O; missing legacy lists mean no auxiliary supervision.',
        'benchmarks': 'Original100 and v4hard280 are exposed regression sets; never training/validation rows. Separate v5 holdout frozen before optimization.',
        'speaker_limit': 'Synthetic wording-family grouping only; no actual speakers, real ASR transcripts or clinical review.',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
    }
    (DATA / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(manifest, ensure_ascii=False, indent=2), flush=True)
    return manifest


if __name__ == '__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    prepare()
