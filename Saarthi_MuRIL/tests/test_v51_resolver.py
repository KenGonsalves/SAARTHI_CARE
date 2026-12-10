import json
import pytest
from medicine_resolver import MedicineResolver, ResolverConfig, normalize, similarity


def span(text, value):
    start=text.index(value)
    return {'label':'MEDICINE','start':start,'end':start+len(value),'text':value}

@pytest.fixture
def resolver():return MedicineResolver()

@pytest.mark.parametrize('word',['OD','BD','TDS','half tablet','आधी गोली','एक गोळी','सकाळ संध्याकाळ','pain','500 mg'])
def test_non_drug_qualifiers_rejected(resolver,word):
    out=resolver.resolve(word,'CLARIFY',[span(word,word)])
    assert out['entities']==[]
    assert out['requires_medicine_confirmation']

@pytest.mark.parametrize('name',['Dolo','डोलो','Pan-D','Pan D','Metformin'])
def test_exact_alias_is_metadata_not_replacement(resolver,name):
    result=resolver.match(name)
    assert result['method']=='exact'
    assert result['score']==1
    assert result['medicine_id']


def test_fuzzy_moderate_confidence_requires_confirmation(resolver):
    result=resolver.match('Azithrel')
    assert .72<=result['score']<.88
    assert result['confirmation_required']


def test_unknown_drug_is_not_forced_to_nearest_known(resolver):
    text='Take Quonexol 275mg tablet'
    out=resolver.resolve(text,'MEDICATION_LOOKUP',[])
    assert out['entities']==[span(text,'Quonexol 275mg tablet')]
    assert out['medicine_resolution'][0]['medicine_id'] is None
    assert out['requires_medicine_confirmation']


def test_strength_and_source_text_unchanged(resolver):
    text='Dolo 650mg tablet was taken'
    result=resolver.resolve(text,'MEDICATION_TAKEN',[span(text,'Dolo')])
    assert result['entities']==[span(text,'Dolo 650mg tablet')]
    assert result['medicine_resolution'][0]['source']['text']=='Dolo 650mg tablet'


def test_lookup_and_clarify_use_target_scores(resolver):
    text='Read Dolo directions, leave Crocin alone.'
    for intent in ['MEDICATION_LOOKUP','CLARIFY']:
        out=resolver.resolve(text,intent,[span(text,'Dolo'),span(text,'Crocin')],lambda e:3 if e['text']=='Dolo' else -2)
        assert out['entities']==[span(text,'Dolo')]


def test_target_tie_preserves_both_and_confirms(resolver):
    text='Dolo or Crocin?'
    out=resolver.resolve(text,'CLARIFY',[span(text,'Dolo'),span(text,'Crocin')],lambda e:0.)
    assert len(out['entities'])==2
    assert out['requires_medicine_confirmation']


def test_trailing_action_removed_without_rewriting_name(resolver):
    text='Fexunil XR taken now'
    result=resolver.resolve(text,'MEDICATION_TAKEN',[span(text,'Fexunil XR taken')])
    assert result['entities']==[span(text,'Fexunil XR')]


def test_not_every_capitalized_word_is_drug(resolver):
    text='Please read the prescription. Comparison pack is on the table. I need help.'
    assert resolver.recover(text)==[]


def test_non_medical_intents_do_not_get_recovered_drugs(resolver):
    assert resolver.resolve('Explain Dolo','OUT_OF_SCOPE',[])['entities']==[]


def test_fuzzy_ties_do_not_choose_identity(tmp_path):
    path=tmp_path/'lex.json';path.write_text(json.dumps({'medicines':[{'id':'a','name':'Medaxon'},{'id':'b','name':'Medaxen'}]}))
    result=MedicineResolver(path).match('Medaxin')
    assert result['method']=='fuzzy_ambiguous' and result['medicine_id'] is None
    assert result['confirmation_required']


def test_csv_and_duplicate_alias_validation(tmp_path):
    path=tmp_path/'lex.csv';path.write_text('id,name,aliases\na,Example,Exampel|Ex ample\n')
    assert MedicineResolver(path).match('Ex ample')['medicine_id']=='a'
    path.write_text('id,name,aliases\na,First,same\nb,Second,same\n')
    with pytest.raises(ValueError,match='Ambiguous'):MedicineResolver(path)


def test_strength_digits_not_normalized_away():
    assert normalize('500 mg')!=normalize('50mg')
    assert similarity('Dolo','Dolo')==1.
    with pytest.raises(ValueError):ResolverConfig(confirm_low=.9,confident=.8)


@pytest.mark.parametrize('text',['Read the medicines for Meena','I took TDS 500mg','I took pain tablet','Read the pill for High blood pressure'])
def test_recovery_does_not_promote_common_words_or_people(resolver,text):
    assert resolver.resolve(text,'MEDICATION_LOOKUP',[])['entities']==[]


@pytest.mark.parametrize('text,value',[('I took Pan D','Pan D'),('Read Pan D tablet instructions','Pan D tablet'),('I took Pan-D 40mg','Pan-D 40mg')])
def test_complete_multiword_gazetteer_alias_recovery(resolver,text,value):
    assert resolver.resolve(text,'MEDICATION_LOOKUP',[])['entities']==[span(text,value)]



def test_enclosing_alias_repairs_partial_neural_boundary(resolver):
    text='I took Pan D tablet'
    result=resolver.resolve(text,'MEDICATION_TAKEN',[span(text,'D tablet')])
    assert result['entities']==[span(text,'Pan D tablet')]
