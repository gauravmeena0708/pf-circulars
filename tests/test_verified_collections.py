"""Shared checks for the collections built from issuer circulars with the collection pipeline.

Add one entry to COLLECTIONS when a collection is built. Each entry names the collection, its document and
relationship counts, queries that must route to it, queries that must not, and (optionally) the unverified
relationship ids that must stay unverified.
"""

from pathlib import Path

import pytest

from epfo.policy_history import PolicyHistory, _normalise
from epfo.policy_registry import select_policy

BASE = Path(__file__).parents[1] / 'policy_data'

COLLECTIONS = [
    dict(
        id='closed_establishments',
        docs=15,
        rels=1,
        route=[
            'how to process pension claim if establishment is closed',
            'who can attest claim form of closed establishment',
            'my company has shut down, how do I get my pension',
            'employer not available to attest claim form',
            'Form 10C closed establishment',
            'payment of PF accumulations after closure of establishment in absence of Form 3A/6A',
        ],
        not_route=[
            'JD closed establishment',
            'inoperative account closed establishment claim',
            'death claim closed establishment nominee',
            'delegation of financial powers for settlement of claims in closed establishments',
            'transfer claim when previous employer closed',
            'pension bank account closed',
            'compliance audit where establishment is closed',
        ],
        effective={'2026-06-29': '2026-06-29'},
    ),
    dict(
        id='inoperative_accounts',
        docs=16,
        rels=14,
        route=[
            'transaction-less accounts SOP version 2',
            'inoperative accounts due diligence',
            'is interest paid on inoperative accounts',
            'when does an account become inoperative',
        ],
        not_route=['delegation of power to authorise claims out of inoperative accounts Account Officer'],
        unverified=['inop-v2-earlier-sop'],
        effective={'2024-08-02': '2024-08-02', '2015-01-12': '2011-04-01', '2026-06-29': '2026-06-29'},
    ),
    dict(
        id='account_freezing',
        docs=2,
        rels=1,
        route=['freezing and defreezing UAN', 'freeze establishment account SOP'],
        not_route=['freezing dearness allowance'],
        effective={'2023-12-22': '2023-12-22', '2024-07-04': '2024-06-30'},
    ),
    dict(
        id='establishment_inspection',
        docs=2,
        rels=0,
        route=['inspection of establishments SOP', 'inspection SOP FAQs'],
        not_route=['compliance audit of exempted trusts'],
        effective={'2023-07-31': '2023-08-01'},
    ),
    dict(
        id='employer_dsc',
        docs=1,
        rels=0,
        route=['employer DSC approval', 'DSC e-sign requests from employer'],
        not_route=['DSC for staff APAR'],
    ),
    dict(
        id='office_accommodation',
        docs=1,
        rels=0,
        route=['SOP for hiring accommodation for EPFO offices'],
        not_route=['residential lease rent entitlement'],
    ),
    dict(
        id='parliament_questions',
        docs=1,
        rels=0,
        route=['SOP for handling Parliament Questions'],
        not_route=['Parliament pension benefits'],
    ),
    dict(
        id='edli_benefits',
        docs=10,
        rels=3,
        effective={'2024-11-18': '2024-04-28', '2025-07-18': '2025-07-18', '2026-06-29': '2026-06-29'},
        route=['EDLI assurance benefit for continuous service', 'ईडीएलआई लाभ'],
        not_route=['EDLI exemption application', 'EDLI investment budget'],
    ),
    dict(
        id='eps_withdrawal',
        docs=6,
        rels=4,
        effective={'2026-06-29': '2026-06-29', '2026-09-25': '2026-09-17', '2026-10-15': '2026-09-17'},
        route=['Form 10C withdrawal benefit', 'scheme certificate service history', 'Table D completed months'],
        not_route=['staff CCS pension', 'higher pension joint option'],
    ),
    dict(
        id='nomination_death_claims',
        docs=3,
        rels=0,
        route=['member e-nomination', 'death claim guardianship certificate', 'nominee legal heir'],
        not_route=['nomination for training', 'nomination of staff liaison officer', 'EDLI assurance benefit'],
    ),
    dict(
        id='is_hardware_norms',
        docs=13,
        rels=4,
        route=[
            'laptop and desktop specifications',
            'IT equipment norms for field offices',
            'obsolescence policy for computer hardware',
        ],
        not_route=['laptop entitlement for officers', 'EPF claim settlement'],
        unverified=['hw-2019-supersedes-2016-norms', 'hw-2019-supersedes-2014-norm'],
        effective={'2025-12-11': '2025-12-11'},
    ),
    dict(
        id='is_security_systems',
        docs=16,
        rels=2,
        route=['issue tracker portal discontinued', 'two factor authentication mandatory for email', 'samadhan setu'],
        not_route=['EPF claim settlement'],
        effective={'2021-12-17': '2021-12-17', '2026-07-23': '2026-07-23'},
    ),
    dict(
        id='spf_interest',
        docs=38,
        rels=0,
        route=['staff provident fund interest rate for employees', 'SPF interest Q3 EPFO staff'],
        not_route=['EPF member interest rate 8.25 percent'],
    ),
    dict(
        id='exemption',
        docs=93,
        rels=30,
        route=[
            'grant of exemption under section 17 for an establishment',
            'compliance audit of exempted establishments',
            'surrender of exemption and transfer of past accumulation',
        ],
        not_route=['EPF claim settlement'],
        unverified=['ex-2014-05-13-modifies-05-08-a', 'ex-2014-05-13-modifies-05-08-b', 'ex-2017-12-01-cites-05-29'],
        effective={'2014-04-22': '2014-04-01', '2015-06-26': '2015-05-29', '2015-09-07': '2015-04-01'},
    ),
    dict(
        id='damages_7a',
        docs=49,
        rels=9,
        route=['levy of damages under section 14B', 'section 7A inquiry guidelines', 'interest under section 7Q'],
        not_route=['EPF claim settlement'],
        unverified=[
            'dm-2016-06-continues-2016-02',
            'dm-2022-08-continues-2017-06',
            'dm-2026-07-supersedes-instructions',
        ],
        effective={
            '2009-02-13': '2009-02-16',
            '2017-02-14': '2017-02-14',
            '2025-11-19': '2025-10-29',
            '2026-07-09': '2026-06-29',
        },
    ),
    dict(
        id='ecr_returns',
        docs=22,
        rels=8,
        route=['electronic challan cum return ECR filing due date', 'UAN activation and Aadhaar bank seeding deadline'],
        not_route=['EPF claim settlement'],
        unverified=[
            'ecr-2024-12-20-extends',
            'ecr-2025-02-06-extends',
            'ecr-2025-02-21-extends',
            'ecr-2025-03-28-extends',
            'ecr-2025-05-30-extends',
        ],
        effective={'2025-07-22': '2025-08-01', '2025-09-26': '2025-09-01'},
    ),
    dict(
        id='claim_forms_payments',
        docs=61,
        rels=8,
        route=['NEFT payment to EPF beneficiaries', 'composite claim form for death cases', 'fake cheques precautions'],
        not_route=['staff provident fund interest rate'],
        unverified=[
            'pay-2011-12-20-modifies-earlier',
            'pay-2015-12-22-edli-continues',
            'pay-2016-01-18-edli-continues',
        ],
        effective={
            '2010-04-28': '2010-04-28',
            '2011-11-24': '2011-12-01',
            '2013-07-12': '2013-07-12',
            '2015-08-18': '2015-08-18',
            '2015-12-04': '2015-12-04',
            '2016-03-09': '2016-03-10',
            '2017-08-21': '2017-08-21',
            '2017-12-13': '2017-12-13',
        },
    ),
    dict(
        id='official_language',
        docs=17,
        rels=0,
        route=['check points official language policy', 'annual Hindi programme compliance'],
        not_route=['EPF claim settlement'],
    ),
    dict(
        id='pension_member_rules',
        docs=29,
        rels=9,
        route=[
            'two years weightage of service pension',
            'change of date of birth pension fund member',
            'Aadhaar as identity document for pensioners',
        ],
        not_route=['EPF claim settlement'],
        unverified=['pen-2016-09-continues-2016-07', 'pen-2017-05-08-cites-2016-07', 'pen-1114-2014-cites-2013'],
        effective={'2006-12-12': '2006-12-12', '2017-06-05': '2017-07-01'},
    ),
    dict(
        id='international_workers',
        docs=34,
        rels=5,
        route=['international worker certificate of coverage', 'social security agreement India'],
        not_route=['EPF claim settlement'],
        unverified=['iw-2012-08-cites-2012-05'],
        effective={
            '2009-01-07': '2008-11-01',
            '2011-04-04': '2011-01-29',
            '2014-07-31': '2014-08-01',
            '2015-02-03': '2015-01-01',
            '2015-07-06': '2015-07-01',
            '2015-07-31': '2015-08-01',
            '2016-03-16': '2016-01-01',
            '2024-02-13': '2024-01-01',
        },
    ),
    dict(
        id='legal_case_handling',
        docs=29,
        rels=6,
        route=['handling of legal cases in field offices', 'legal dashboard data entry'],
        not_route=['panel advocate fee'],
    ),
    dict(
        id='quality_complaints',
        docs=8,
        rels=1,
        route=['ISO 9001 certification field offices', 'public interest disclosure complaint procedure'],
        not_route=['EPF claim settlement'],
        effective={'2014-12-24': '2014-12-24'},
    ),
    dict(
        id='ltc',
        docs=30,
        rels=20,
        route=[
            'LTC to North East by air',
            'special cash package in lieu of LTC',
            'Is Vande Bharat allowed under LTC?',
            'एलटीसी पर हवाई यात्रा',
        ],
        not_route=['long-term care LTC ISSA webinar', 'LTC for EPF members', 'delegation of powers for LTC advance'],
        effective={
            '2012-05-18': '2012-05-02',
            '2016-09-14': '2016-09-26',
            '2017-09-27': '2017-07-01',
            '2018-09-25': '2018-09-26',
            '2020-10-16': '2020-10-12',
            '2020-10-22': '2020-09-26',
            '2022-10-13': '2022-09-26',
            '2025-10-30': '2024-09-26',
        },
    ),
    dict(
        id='tour_travel',
        docs=19,
        rels=8,
        route=[
            'daily allowance on official tour',
            'time limit for TA claim',
            'hotel accommodation entitlement on tour for level 10',
            'air ticket booking on official tour from authorised agents',
            'TA to witness in disciplinary inquiry',
        ],
        not_route=[
            'TA on transfer',
            'Tejas express on LTC',
            'internal audit tour programme 2019',
            'dearness allowance from January 2026',
            'delegation of powers to sanction TA advance',
        ],
        effective={
            '2012-10-26': '2008-09-01',
            '2017-07-18': '2017-07-01',
            '2018-03-28': '2018-03-13',
            '2022-01-21': '2022-01-01',
        },
    ),
]


def history(cid):
    return PolicyHistory(BASE / cid / 'policy.json')


@pytest.mark.parametrize('c', COLLECTIONS, ids=lambda c: c['id'])
def test_registered_counts_and_routing(c):
    h = history(c['id'])
    assert len(h.documents) == c['docs'] and len(h.relationships) == c['rels']
    for q in c['route']:
        assert select_policy(q) is not None and select_policy(q).id == c['id'], q
    for q in c['not_route']:
        p = select_policy(q)
        assert p is None or p.id != c['id'], q


@pytest.mark.parametrize('c', COLLECTIONS, ids=lambda c: c['id'])
def test_every_document_is_source_checked_with_its_subject_on_the_page(c):
    h = history(c['id'])
    for d in h.documents.values():
        assert (
            d['verification'] == 'source_checked'
            and d['source_url'].startswith('https://')
            and d['source_host_kind'] == 'issuer_hosted'
        )
        ev = d['subject_evidence']
        assert ev['document_id'] == d['id'] and _normalise(ev['quote']) in _normalise(
            h.page(d['id'], ev['page_number'])['text']
        ), d['id']


@pytest.mark.parametrize('c', COLLECTIONS, ids=lambda c: c['id'])
def test_dates_ids_and_effective_dates(c):
    h = history(c['id'])
    for d in h.documents.values():
        assert d['issued_on'] in d['id'] or d.get('date_note'), d['id']
    got = {d['issued_on']: d['effective_from'] for d in h.documents.values() if d['effective_from']}
    assert got == c.get('effective', {})


@pytest.mark.parametrize('c', COLLECTIONS, ids=lambda c: c['id'])
def test_generic_supersession_stays_unverified_and_consultation_gives_no_evidence(c):
    h = history(c['id'])
    rels = {r['id']: r for r in h.snapshot('2026-12-31')['relationships']}
    for rid in c.get('unverified', []):
        assert rels[rid]['verification'] == 'target_unverified' and rels[rid]['status'] == 'relationship_unverified'
    drafts = {d['id'] for d in h.documents.values() if d.get('document_role') == 'consultation'}
    if drafts:
        report = h.search('draft rules comments', '2026-12-31')
        assert not drafts & {e['document_id'] for e in report['evidence']}


@pytest.mark.parametrize('c', COLLECTIONS, ids=lambda c: c['id'])
def test_issue_date_cutoff_hides_later_documents(c):
    h = history(c['id'])
    latest = max(d['issued_on'] for d in h.documents.values())
    earlier = [d['issued_on'] for d in h.documents.values() if d['issued_on'] < latest]
    cutoff = max(earlier) if earlier else latest
    snap = h.snapshot(cutoff)
    assert all(d['issued_on'] <= cutoff for d in snap['documents'])
    assert not any(d['issued_on'] == latest for d in snap['documents']) or cutoff == latest
