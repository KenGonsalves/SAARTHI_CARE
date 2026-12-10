"""Contracts for grouped v5 contrasts and source-preserving noisy spans."""
import copy
import hashlib
import json
from pathlib import Path

from build_v5_data import generate_additions, render, validate_rows, verify_isolation
from generate_data import ROOT


def test_render_noise_preserves_main_and_auxiliary_offsets():
    text, entities, candidates, verification = render(
        'Please {ACTION} {M} {DOSAGE} {FREQUENCY}; leave {D} alone.',
        {'ACTION': 'stop', 'M': 'Example 500 mg tablet', 'DOSAGE': 'half tablet',
         'FREQUENCY': 'subah shaam', 'D': 'Other XR'}, 'CLARIFY', 'spacing')
    assert '500mg' in text
    assert any(s['label'] == 'DOSAGE' and s['text'] == '500mg' for s in verification)
    assert {s['label'] for s in verification} == {'ACTION', 'DOSAGE', 'FREQUENCY'}
    assert [s['target'] for s in candidates] == [True, False]
    for span in entities + candidates + verification:
        assert text[span['start']:span['end']] == span['text']


def test_all_contrasts_translations_and_noise_share_family():
    rows = generate_additions('train')
    emergency = [r for r in rows if r['phenomenon'] == 'emergency_contrast']
    family = emergency[0]['wording_family']
    group = [r for r in emergency if r['wording_family'] == family]
    assert {r['language'] for r in group} == {'en', 'hi', 'mr', 'hi-en', 'mr-en'}
    assert {'current_self', 'current_third_party', 'negated', 'resolved',
            'informational', 'reported_history', 'fictional'} <= {r['contrast'] for r in group}
    assert {r['intent'] for r in group if r['contrast'] in {'current_self', 'current_third_party'}} == {'SOS_REQUEST'}
    assert {r['intent'] for r in group if r['contrast'] not in {'current_self', 'current_third_party'}} == {'OUT_OF_SCOPE'}
    assert {'phonetic', 'dropped_postpositions', 'spacing'} <= {r['noise'] for r in group}


def test_medication_advice_is_never_a_dose_confirmation():
    rows = generate_additions('train')
    advice = [r for r in rows if r['phenomenon'] == 'medication_change_query']
    assert advice and {r['intent'] for r in advice} == {'CLARIFY'}
    assert all(r['verification_entities'] for r in advice)
    assert any('double' in r['text'] for r in advice)


def test_isolation_rejects_translated_family_crossing_split_and_reserved_text():
    a = {'id': 'a', 'text': 'Distinct first wording', 'language': 'en', 'wording_family': 'f'}
    b = {'id': 'b', 'text': 'दुसरा मजकूर', 'language': 'mr', 'wording_family': 'f'}
    import pytest
    with pytest.raises(ValueError, match='family'):
        verify_isolation({'train': [a], 'validation': [b]}, [])
    with pytest.raises(ValueError, match='reserved'):
        verify_isolation({'train': [a]}, [dict(a, id='heldout', language='hi')])


def test_generated_rows_have_clean_auxiliary_and_primary_spans():
    rows = generate_additions('train')
    original = copy.deepcopy(rows)
    validate_rows(rows)
    assert rows == original


def test_frozen_artifacts_and_original_v4_prefixes_when_prepared():
    data = ROOT / 'data_v5'
    if not (data / 'manifest.json').exists():
        import pytest
        pytest.skip('Run build_v5_data.py for the generated-artifact check')
    manifest = json.loads((data / 'manifest.json').read_text())
    frozen = json.loads((data / 'fresh_holdout_frozen.json').read_text())
    assert frozen == manifest['fresh_holdout_frozen']
    for split in ('train', 'validation', 'fresh_holdout'):
        payload = (data / f'{split}.jsonl').read_bytes()
        assert hashlib.sha256(payload).hexdigest() == manifest['splits'][split]['sha256']
        if split != 'fresh_holdout':
            assert payload.startswith((ROOT / 'data_v4' / f'{split}.jsonl').read_bytes())
    assert frozen['sha256'] == manifest['splits']['fresh_holdout']['sha256']
