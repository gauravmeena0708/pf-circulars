import json
import re
import sqlite3
from datetime import date

import pytest

from epfo.answer_generator import bounded_prompt
from epfo.named_circulars import CircularIndex, add_named, named_dates, rank
from epfo.policy_history import PolicyHistory
from epfo.policy_registry import registered_policies
from epfo.policy_router import route_retrieval

REPORTED = (
    'when was major and minor category of member profile change introduced and by which circular? '
    'check circular related to 12 feb march 2021'
)
CLASSIFIED = 'Minor and Major "correction" are classified as below'


@pytest.mark.parametrize(
    'question,expected',
    [
        ('circular of 12 feb 2021', [date(2021, 2, 12)]),
        ('circular dated 12th February, 2021', [date(2021, 2, 12)]),
        ('letter of February 12, 2021', [date(2021, 2, 12)]),
        ('circular dated 12.02.2021', [date(2021, 2, 12)]),
        ('order dated 2021-02-12', [date(2021, 2, 12)]),
        ('circular of 12 feb or march 2021', [date(2021, 2, 12), date(2021, 3, 12)]),
        ('circular of 31 february 2021', []),
        ('interest credited up to 31 March 2021', []),
        ('', []),
    ],
)
def test_dates_are_read_only_when_the_question_is_about_a_document(question, expected):
    assert named_dates(question) == expected


def _index(tmp_path, rows):
    path = tmp_path / 'passages.db'
    with sqlite3.connect(path) as db:
        db.execute('create table passages (id integer primary key, text text not null, metadata text not null)')
        db.executemany(
            'insert into passages values (?, ?, ?)',
            [
                (i, text, json.dumps({'circular_no': number, 'date': day, 'title': title, 'page_number': '1-2'}))
                for i, (number, day, title, text) in enumerate(rows)
            ],
        )
    db.close()
    return CircularIndex(path)


WSU = ('WSU/KYC/Correction process (E-15189)/2874', '12/02/2021', 'Member profile correction')
ROWS = [
    (*WSU, 'To all regional offices. Sub: Member profile correction. Ref: earlier circulars.'),
    (*WSU, 'Complete change of profile is not allowed except in extreme situations.'),
    (*WSU, CLASSIFIED + ': a minor correction expands the name.'),
    (*WSU, 'A change of surname after marriage is minor. All others are major.'),
    ('HRM/2021/55', '12/02/2021', 'Printing of diaries', 'Printing and distribution of diaries and calendars.'),
    ('WSU/KYC/99', '13/02/2021', 'Other', 'Major and minor profile change correction category.'),
]


def test_named_circular_brings_its_relevant_passages_not_only_its_opening(tmp_path):
    chunks = _index(tmp_path, ROWS).find(REPORTED)
    text = '\n'.join(c['text'] for c in chunks)
    assert CLASSIFIED in text and 'All others are major' in text
    assert {c['metadata']['circular_no'] for c in chunks} == {WSU[0]}
    # A document-wide page range is never presented as the page of an excerpt.
    assert all(c['metadata']['page_number'] is None for c in chunks)


def test_circular_is_found_by_number_and_respects_the_evidence_date(tmp_path):
    index = _index(tmp_path, ROWS)
    question = 'What does wsu/kyc/correction process(E-15189)/2874 say on minor correction?'
    assert CLASSIFIED in index.find(question)[0]['text']
    assert index.find(question, cutoff=date(2021, 2, 11)) == []


def test_unrelated_circular_of_the_same_date_is_not_added(tmp_path):
    assert _index(tmp_path, ROWS[4:]).find(REPORTED) == []


def test_named_excerpts_come_first_and_replace_the_hits_they_contain():
    named = [{'text': 'one\ntwo', 'metadata': {}}]
    assert add_named([{'text': 'two'}, {'text': 'three'}], named) == [*named, {'text': 'three'}]


def test_general_search_uses_the_named_circular_and_survives_a_failed_lookup(tmp_path):
    hits = [{'text': 'similar text', 'metadata': {}}]
    index = _index(tmp_path, ROWS)
    result = route_retrieval(
        REPORTED, '2026-01-01', lambda: list(hits), mode='hybrid', named_search=lambda day: index.find(REPORTED, day)
    )
    assert CLASSIFIED in result['chunks'][0]['text'] and result['chunks'][-1] == hits[0]

    def broken(day):
        raise sqlite3.OperationalError('no such table')

    assert route_retrieval(REPORTED, '2026-01-01', lambda: hits, mode='hybrid', named_search=broken)['chunks'] == hits


@pytest.mark.parametrize(
    'question',
    [REPORTED, 'When was the minor and major category of member profile change introduced and by which circular?'],
)
@pytest.mark.parametrize('limit', [18000, 9000])
def test_2021_circular_reaches_the_model(question, limit):
    result = route_retrieval(question, '2026-12-16', list)
    prompt = bounded_prompt(question, result['chunks'], policy_context=result['policy_context'], limit=limit)
    assert 'E-15189)/2874 | Date: 2021-02-12' in prompt
    assert CLASSIFIED in prompt or 'Authority competent to approve “Minor” and “Major” corrections' in prompt


def test_named_curated_circular_respects_the_evidence_date():
    result = route_retrieval(REPORTED, '2021-01-01', list)
    assert not any(c['metadata'].get('named_in_question') for c in result['chunks'])


def test_indexed_dates_are_ordered_by_day_when_trimming():
    chunks = [
        {'text': 'old ' * 1000, 'metadata': {'title': 'Old', 'date': '2012-01-01'}},
        {'text': 'new ' * 1000, 'metadata': {'title': 'New', 'date': '05/06/2024'}},
    ]
    prompt = bounded_prompt('rules', chunks, policy_context={'as_of': '2025-01-01', 'limitations': []}, limit=9000)
    assert 'Title: New' in prompt and 'Title: Old' not in prompt


@pytest.mark.parametrize('identity', [{'policy_document_id': True}, {'circular_no': True}])
def test_named_consultation_draft_is_not_evidence(identity):
    """A draft stays out even when the index holds its passages, with or without the policy id."""
    history = PolicyHistory(next(p.path for p in registered_policies() if p.id == 'staff_transfer'))
    draft = next(d for d in history.documents.values() if d.get('document_role') == 'consultation')
    meta = {'date': draft['issued_on']}
    if 'policy_document_id' in identity:
        meta['policy_document_id'] = draft['id']
    else:
        meta['circular_no'] = 'HO No. ' + re.sub(r'^HO No\.? ?', '', draft['circular_no'])
    question = f"What does the transfer policy circular {draft['circular_no']} dated {draft['issued_on']} say?"
    result = route_retrieval(
        question,
        '2026-01-01',
        list,
        mode='staff_transfer',
        named_search=lambda day: [{'text': 'DRAFT PROPOSAL', 'metadata': dict(meta, named_in_question=True)}],
    )
    assert not any('DRAFT PROPOSAL' in c['text'] for c in result['chunks'])


def test_word_endings_do_not_hide_the_right_page():
    question = 'who approves corrections under the circular dated 12.02.2021'
    pages = [{'text': 'Correction in member profile.'}, {'text': 'Authority competent to approve a correction.'}]
    assert rank(question, pages)[0][1] is pages[1]
