import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from epfo.answer_generator import bounded_prompt
from epfo.glossary import glossary_section
from epfo.policy_registry import select_policy
from epfo.spelling import finds_topic, suggest
from web_api import app as module

client = TestClient(module.app, headers={'X-Workspace-Session': 'b' * 32})


@pytest.mark.parametrize(
    'typed, expected',
    [
        ('inpoerative accounts circulars', 'inoperative accounts circulars'),
        ('inporative accounts', 'inoperative accounts'),
        ('in-operative accounts', 'inoperative accounts'),
        ('Joint decleration documents', 'Joint declaration documents'),
        ('widrawal of pf', 'withdrawal of pf'),
        ('DEARNES ALLOWANCE', 'DEARNESS ALLOWANCE'),
    ],
)
def test_near_misses_are_corrected(typed, expected):
    assert suggest(typed) == expected


@pytest.mark.parametrize(
    'question',
    [
        'operative accounts',
        'Which office revises an existing PPO including PoHW?',
        'how to process pension claim if establishment is closed',
        'mera pension kaise milega',
        'WSU/2023/12/InoperativeAccountsinEPF/3978 dated 02.08.2024',
        'write to ro.exampel@epfindia.gov.in',
        'निष्क्रिय खाता परिपत्र',
    ],
)
def test_real_words_references_and_other_languages_are_left_alone(question):
    assert suggest(question) is None


def test_evaluation_questions_are_not_rewritten():
    cases = json.loads(Path('eval/answers/cases.json').read_text(encoding='utf-8'))
    cases = cases if isinstance(cases, list) else cases['cases']
    assert cases
    assert {c['question']: s for c in cases if (s := suggest(c['question']))} == {}


def test_only_a_correction_that_finds_a_topic_is_applied():
    assert finds_topic('inpoerative accounts', 'inoperative accounts')
    assert not finds_topic('inoperative accounts', None)
    assert select_policy('widrawal of pf') is select_policy('withdrawal of pf') is None
    assert not finds_topic('widrawal of pf', 'withdrawal of pf')


def _search(monkeypatch, question, **controls):
    monkeypatch.setattr(module, 'hybrid_search', lambda question, extra=0: [])
    monkeypatch.setattr(module.currency, 'build_currency', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'corpus_date', lambda: None)
    return client.post('/api/search', json={'question': question, **controls}).json()


def test_misspelt_topic_reaches_its_policy_and_says_so(monkeypatch):
    result = _search(monkeypatch, 'inpoerative accounts circulars')
    assert result['route'] == 'inoperative_accounts_policy' and result['sources']
    assert result['question'] == 'inpoerative accounts circulars'
    assert result['searched_question'] == 'inoperative accounts circulars'
    assert result['suggestion'] is None


def test_other_corrections_are_offered_when_nothing_is_found(monkeypatch):
    result = _search(monkeypatch, 'widrawal of pf')
    assert result['sources'] == []
    assert result['suggestion'] == 'withdrawal of pf' and result['searched_question'] is None


def test_a_chosen_search_mode_is_never_rerouted(monkeypatch):
    result = _search(monkeypatch, 'inpoerative accounts circulars', policy='hybrid')
    assert result['route'] == 'hybrid'
    assert result['suggestion'] == 'inoperative accounts circulars'


def test_model_is_told_what_da_means_and_not_to_guess():
    source = {'text': "the same shall automatically come to the DA's login", 'metadata': {}}
    prompt = bounded_prompt('how to process pension claim', [source])
    assert 'DA = Dealing Assistant' in prompt
    assert 'Never guess what an abbreviation means' in prompt
    assert 'expand unfamiliar abbreviations' not in prompt


def test_glossary_lists_only_abbreviations_in_use():
    assert glossary_section(['a DAY of data']) == ''
    assert glossary_section(['two PPOs']) == 'Abbreviations: PPO = Pension Payment Order.\n'


def test_glossary_never_displaces_a_source():
    source = {'text': "the DA's login " + 'x' * 5000, 'metadata': {}}
    size = len(bounded_prompt('claims', [source]).encode('utf-8'))
    prompt = bounded_prompt('claims', [source], limit=size - 1)
    assert 'x' * 5000 in prompt and 'Abbreviations:' not in prompt
