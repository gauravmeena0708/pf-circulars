"""Matter isolation, dated changes and honest gaps for staff-policy collections."""

import json

import pytest
from fastapi.testclient import TestClient

from epfo.policy_history import PolicyHistory
from epfo.policy_registry import registered_policies, select_policy
from epfo.policy_router import route_retrieval
from web_api.app import app


def history(id):
    return PolicyHistory(next(p.path for p in registered_policies() if p.id == id))


@pytest.mark.parametrize(
    'question,policy',
    [
        ('Delegation of powers for physical infrastructure', 'delegation'),
        ('Who has sanctioning authority for medical reimbursement?', 'delegation'),
        ('Briefcase reimbursement for EPFO employees', 'employee_benefits'),
        ('Laptop entitlement for officers', 'employee_benefits'),
        ('Newspaper reimbursement', 'employee_benefits'),
        ('Reimbursement of mobile phone bills', 'employee_benefits'),
        ('Medical reimbursement for retired EPFO staff', 'employee_benefits'),
        ('Fixed medical allowance to both spouses', 'employee_benefits'),
        ('Health check-up facility for EPFO employees under 40', 'employee_benefits'),
        ('Annual medical examination for Group A officers', 'employee_benefits'),
        ('Medical advance for emergency hospitalisation of EPFO staff', 'employee_benefits'),
        ('Cashless medical scheme for retired EPFO employees', 'employee_benefits'),
    ],
)
def test_collection_routing(question, policy):
    assert select_policy(question).id == policy


def test_member_entitlements_do_not_become_staff_benefits():
    assert select_policy('EPF member illness advance').id == 'advances'
    assert select_policy('advance for medical treatment of member under para 68J').id == 'advances'
    assert select_policy('EPS pension medical reimbursement') is None


def test_briefcase_history_preserves_checked_corrigendum_and_supersession():
    h = history('employee_benefits')
    early = h.search('briefcase entitlement', '2024-09-30')
    assert not any(d['issued_on'] >= '2024-10-01' for d in early['documents'])
    report = h.search('briefcase entitlement', '2024-10-15')
    assert report['selected_topics'] == ['briefcase']
    assert all('briefcase' in d['topics'] for d in report['documents'])
    changed = next(d for d in report['documents'] if d['issued_on'] == '2024-10-01')
    assert changed['effective_from'] == '2024-10-01'
    assert any(r['source'] == changed['id'] and r['type'] == 'supersedes' for r in report['relationships'])
    later = next(d for d in report['documents'] if d['issued_on'] == '2024-10-15')
    assert later['status'] == 'effective_date_established'
    assert len([r for r in report['relationships'] if r['source'] == later['id'] and r['type'] == 'supersedes']) == 2
    assert 'Levels 6 and 7' in h.pages[later['id']][0]['text']
    assert not report['coverage']['complete_applicability_established']
    text = next(p['text'] for p in h.pages[changed['id']] if p['page_number'] == 1)
    assert 'Rs. 4,375/-' in text and 'visually' in h.pages[changed['id']][0]['extraction_method']


def test_laptop_adoption_not_backdated_to_the_attached_2023_om():
    h = history('employee_benefits')
    assert all(d['issued_on'] != '2024-12-18' for d in h.search('laptop', '2024-12-17')['documents'])
    report = h.search('laptop entitlement', '2024-12-18')
    latest = next(d for d in report['documents'] if d['issued_on'] == '2024-12-18')
    assert latest['effective_from'] is None
    assert any(r['source'] == latest['id'] and r['type'] == 'partially_modifies' for r in report['relationships'])
    assert report['selected_topics'] == ['devices']


def test_pid_layers_remain_distinct_and_dates_come_from_issuing_letter():
    h = history('delegation')
    before = h.search('physical infrastructure PID', '2023-03-08')
    assert not any(d['issued_on'] == '2023-03-09' for d in before['documents'])
    report = h.search('physical infrastructure PID', '2023-03-09')
    latest = next(d for d in report['documents'] if d['issued_on'] == '2023-03-09')
    rel = next(r for r in report['relationships'] if r['source'] == latest['id'])
    assert rel['type'] == 'references' and 'Distinct authority layers' in rel['scope']
    assert all('infrastructure' in d['topics'] for d in report['documents'])
    assert any(r['type'] == 'clarifies' for r in report['relationships'])


def test_medical_gaps_are_honest_and_supplementary_sources_stay_in_matter():
    report = route_retrieval(
        'Medical reimbursement for retired EPFO employees',
        '2026-10-29',
        lambda: [
            {'text': 'Medical reimbursement for EPFO employees', 'metadata': {'date': '28/01/2022'}},
            {'text': 'Laptop entitlement for EPFO officers', 'metadata': {'date': '18/12/2024'}},
        ],
    )
    context = report['policy_context']
    assert context['selected_topics'] == ['medical']
    assert not context['coverage']['documents_without_page_text']
    assert context['conclusion'] == 'complete_applicability_not_established'
    supplementary = [c for c in report['chunks'] if c['metadata']['page_provenance'] == 'document_only']
    assert [c['text'] for c in supplementary] == ['Medical reimbursement for EPFO employees']


def test_multiple_matters_keep_both_and_skip_unrelated_medical_records():
    report = history('employee_benefits').search('briefcase and laptop eligibility', '2026-10-29')
    assert set(report['selected_topics']) == {'briefcase', 'devices'}
    assert all(set(d['topics']).intersection({'briefcase', 'devices'}) for d in report['documents'])


def test_consultation_does_not_supply_operative_delegation_evidence():
    h = history('delegation')
    doc = next(d for d in h.documents.values() if d.get('document_role') == 'consultation')
    report = h.search('general administration financial powers revision', '2026-10-29')
    assert doc['id'] in {d['id'] for d in report['documents']}
    assert doc['id'] not in {e['document_id'] for e in report['evidence']}


def test_delegation_collection_has_no_jd_process_documents_and_name_correction_lives_in_claim_authority():
    h = history('delegation')
    assert not any(i.startswith('jd-') for i in h.documents)
    assert not any(r['source'].startswith('jd-') or r['target'].startswith('jd-') for r in h.relationships)
    assert 'member_profile' not in {t['id'] for t in h.policy['topics']}
    claims = history('claim_authority')
    report = claims.search('PF member name correction powers delegated', '2026-10-29', topics=['name_correction'])
    assert {d['issued_on'] for d in report['documents']} == {'2016-11-16', '2017-10-31'}
    assert any('Joint Declaration' in l for l in claims.policy['limitations'])


@pytest.mark.parametrize(
    'query', ['Joint Declaration SOP', 'JD process for name correction', 'Aadhaar seeding in UAN powers']
)
def test_jd_and_aadhaar_questions_do_not_route_to_delegation(query):
    policy = select_policy(query)
    assert policy is not None and policy.id in {'jd', 'aadhaar'}


def test_api_matter_controls_filter_inventory_and_explicit_evidence():
    client = TestClient(app, headers={'X-Workspace-Session': '7' * 32})
    response = client.get('/api/policies/employee_benefits?topic=newspaper&as_of=2026-10-29')
    assert response.status_code == 200
    assert response.json()['selected_topics'] == ['newspaper']
    assert all('newspaper' in d['topics'] for d in response.json()['documents'])
    assert client.get('/api/policies/employee_benefits?topic=unknown').status_code == 422
    result = client.post(
        '/api/search', json={'question': 'What are the limits?', 'policy': 'employee_benefits', 'topic': 'newspaper'}
    ).json()
    assert result['policy_context']['selected_topics'] == ['newspaper']
    assert result['sources'] and all('Newspaper' in s['metadata']['title'] for s in result['sources'])
    assert (
        client.post(
            '/api/search', json={'question': 'limits?', 'policy': 'employee_benefits', 'topic': 'unknown'}
        ).status_code
        == 422
    )


def test_new_archive_hashes_and_physical_page_maps_match_extracted_sources():
    for policy in registered_policies()[:2]:
        h = PolicyHistory(policy.path)
        for doc in h.documents.values():
            if not doc.get('source_file'):
                continue
            source = json.loads((policy.path.parent / doc['source_file']).read_text(encoding='utf-8'))
            assert len(source['pdf_sha256']) == 64 and doc['source_url'].startswith('https://')
            assert all(1 <= p['page_number'] <= source['total_pdf_pages'] for p in source['pages'])


def test_medical_matters_are_separate_and_keep_dates_and_amounts():
    h = history('employee_benefits')
    assert {'medical', 'fma', 'health_checkup'} <= {t['id'] for t in h.policy['topics']}
    fma = h.search('fixed medical allowance for both spouses', '2026-12-21')
    assert fma['selected_topics'] == ['fma']
    assert all('fma' in d['topics'] for d in fma['documents'])
    rates = {d['issued_on']: d for d in fma['documents']}
    assert rates['2010-01-11']['effective_from'] == '2009-01-01'
    assert rates['2013-06-13']['effective_from'] == '2013-03-01'
    assert not any(d['issued_on'] == '2025-02-25' for d in h.search('FMA', '2025-02-24')['documents'])
    clarifies = [r for r in fma['relationships'] if r['type'] == 'clarifies']
    assert [r['target'] for r in clarifies] == [rates['2013-06-13']['id']]


def test_health_checkup_extensions_are_scoped_and_table_was_transcribed():
    h = history('employee_benefits')
    report = h.search('health checkup for employees under 40', '2024-10-25')
    assert report['selected_topics'] == ['health_checkup']
    latest = next(d for d in report['documents'] if d['issued_on'] == '2024-10-25')
    rel = next(r for r in report['relationships'] if r['source'] == latest['id'])
    assert rel['type'] == 'partially_modifies' and 'under 40' in rel['scope']
    page = h.pages[latest['id']][0]
    assert 'Rs. 1,000/-' in page['text'] and 'visually' in page['extraction_method']
    assert not any(d['issued_on'] == '2024-10-25' for d in h.search('health checkup', '2024-10-24')['documents'])


def test_typed_dates_and_data_requests_are_recorded_honestly():
    h = history('employee_benefits')
    docs = {d['id'][-6:]: d for d in h.documents.values()}
    assert docs['908acb']['issued_on'] == '2015-11-27' and '03.12.2015' in docs['908acb']['date_note']
    assert docs['443935']['issued_on'] == '2009-08-13'
    for key in ('1350ba', 'cfc51d', 'a77bb4'):
        assert 'establish' in docs[key]['notes'] or 'does not' in docs[key]['notes']
    assert all(d['verification'] == 'source_checked' for d in h.documents.values() if 'medical' in d['topics'])


@pytest.mark.parametrize(
    'question',
    [
        '68J advance for heart surgery of spouse',
        'medical advance under 68J',
        'Form 31 advance for illness',
        'पैरा 68J के तहत बीमारी के लिए अग्रिम',
        'EPFO subscriber medical advance under para 68J',
        'medical advance for EPFO members hospitalisation',
        'health checkup for EPFO members',
    ],
)
def test_member_advances_under_para_68j_never_reach_staff_medical_benefits(question):
    policy = select_policy(question)
    assert policy is None or policy.id == 'advances'


def test_bare_para_68j_questions_reach_member_advances():
    assert select_policy('68J advance').id == 'advances'
    assert select_policy('68th meeting of executive committee') is None
