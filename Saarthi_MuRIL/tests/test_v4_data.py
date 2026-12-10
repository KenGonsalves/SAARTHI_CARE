"""Data-contract tests: grouped isolation, immutable base and clean offset labels."""
import hashlib
import json
from pathlib import Path

from build_v4_data import NearIndex, quarantine, render, structure
from generate_data import ROOT, canonical, read_rows


def sample(ident, text, family, template=None):
    return {'id': ident, 'text': text, 'language': 'en', 'wording_family': family,
            'template_signature': structure(template or text)}


def test_render_targets_do_not_swallow_adjacent_action_words():
    text, entities, candidates = render(
        '{M}: taken at {TIME}; {D} is unchanged.',
        {'M': 'Example Retard', 'D': 'Different XL capsule', 'TIME': 'nine thirty'},
        'MEDICATION_TAKEN',
    )
    assert [(entity['label'], entity['text']) for entity in entities] == [
        ('MEDICINE', 'Example Retard'), ('TIME', 'nine thirty')]
    assert [candidate['target'] for candidate in candidates] == [True, False]
    for span in entities + candidates:
        assert text[span['start']:span['end']] == span['text']


def test_quarantine_protects_whole_translated_reversed_family():
    reserved = [sample('reserved', 'give Alex the map pin for where I am now', 'old',
                       'give {CAREGIVER} the map pin for where I am now')]
    candidates = [
        sample('near', 'You may give Jo a map pin for where I am, the stairwell', 'pair',
               'You may give {CAREGIVER} a map pin for where I am, {LOCATION}'),
        sample('translation', 'An unrelated-looking translation of the same family', 'pair'),
        sample('other', 'Completely distinct dose receipt wording here', 'keep'),
    ]
    kept, hits = quarantine(candidates, reserved, 'train')
    assert [row['id'] for row in kept] == ['other']
    assert len(hits) == 1
    assert hits[0]['channel'] == 'template_signature'


def test_masked_candidate_index_deduplicates_slot_variants():
    rows = [sample(str(i), f'Please write medicine{i} as swallowed and leave the rest alone',
                   'one', 'Please write {M} as swallowed and leave the rest alone') for i in range(100)]
    index = NearIndex(rows)
    assert len(index.rows['text']) == 100
    assert len(index.rows['template_signature']) == 1


def test_exact_duplicate_detection_ignores_language_label():
    original = sample('original', 'Please mark this dose as taken', 'old')
    candidate = sample('mixed', original['text'], 'new')
    candidate['language'] = 'mr-en'
    hit = NearIndex([original]).witness(candidate)
    assert hit['kind'] == 'exact_text'
    assert hit['other_id'] == 'original'


def test_generated_data_manifest_and_immutable_prefix():
    manifest = json.loads((ROOT / 'data_v4/manifest.json').read_text())
    freeze = json.loads((ROOT / 'data_v4/fresh_holdout_frozen.json').read_text())
    assert freeze['sha256'] == manifest['splits']['fresh_holdout']['sha256']
    owners = {}
    groups = {}
    for split in ('train', 'validation', 'fresh_holdout'):
        path = ROOT / 'data_v4' / f'{split}.jsonl'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['splits'][split]['sha256']
        if split != 'fresh_holdout':
            assert path.read_bytes().startswith((ROOT / 'data_v3' / f'{split}.jsonl').read_bytes())
        rows = read_rows(path)
        assert len(rows) == manifest['splits'][split]['rows']
        for row in rows:
            text_key = canonical(row['text'])
            assert owners.setdefault(text_key, split) == split
            family = row.get('wording_family', row.get('template_group'))
            if family:
                assert groups.setdefault(family, split) == split
            previous = -1
            for entity in row['entities']:
                assert row['text'][entity['start']:entity['end']] == entity['text']
                assert entity['start'] >= previous
                previous = entity['end']
            for candidate in row.get('candidate_medicines', []):
                assert row['text'][candidate['start']:candidate['end']] == candidate['text']
