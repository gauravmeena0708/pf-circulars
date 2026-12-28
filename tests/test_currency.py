import json
import sqlite3
from datetime import date

import pytest
from fastapi.testclient import TestClient

from epfo import currency
from epfo.answer_generator import format_prompt
from web_api import app as module


def chunk(day, no, title='Circular'):
    return {
        'text': 'body',
        'metadata': {
            'title': title,
            'circular_no': no,
            'date': day,
            'english_pdf_link': f'https://www.epfindia.gov.in/{no}.pdf',
        },
    }


def test_issue_dates_parse_from_every_format_in_the_index():
    assert currency.parse_issue_date('30/05/2025') == date(2025, 5, 30)
    assert currency.parse_issue_date('2025-05-30') == date(2025, 5, 30)
    assert currency.parse_issue_date('dated 11/11/2019 ') == date(2019, 11, 11)
    assert currency.parse_issue_date('Statutory Manual') is None
    assert currency.parse_issue_date('31/02/2020') is None
    assert currency.parse_issue_date(None) is None


def test_current_questions_are_detected():
    assert currency.asks_for_current('What is the current rate of interest?')
    assert currency.asks_for_current('वर्तमान नियम क्या है')
    assert not currency.asks_for_current('What was the rate in 2015?')


def test_newer_related_circulars_are_flagged_and_deduplicated():
    cited = [chunk('01/03/2019', 'A/1'), chunk('10/09/2018', 'A/0')]
    extras = [
        chunk('15/06/2022', 'B/2', 'Later revision'),
        chunk('15/06/2022', 'B/2', 'Later revision'),
        chunk('01/01/2017', 'C/3'),
        chunk(None, 'D/4'),
    ]
    result = currency.build_currency(
        cited, extras, 'What is the latest limit?', today=date(2026, 11, 2), corpus_as_of=date(2026, 8, 3)
    )
    assert result['newest_cited'] == '2019-03-01' and result['oldest_cited'] == '2018-09-10'
    assert [c['circular_no'] for c in result['newer_related']] == ['B/2']
    assert result['level'] == 'warning' and result['stale'] and result['asked_for_current']
    assert 'Newer circulars' in result['notice'] and '3 Aug 2026' in result['notice']
    assert 'may have amended or replaced' in result['notice']


def test_recent_sources_without_newer_hits_are_only_a_caution():
    result = currency.build_currency(
        [chunk('10/09/2026', 'A/1')], [chunk('01/01/2020', 'B/1')], today=date(2026, 11, 2)
    )
    assert result['level'] == 'caution' and not result['newer_related'] and not result['stale']
    assert 'does not prove' not in result['notice']  # only said when a staleness or "current" signal exists


def test_undated_manual_sources_are_disclosed_not_guessed():
    result = currency.build_currency([chunk('Statutory Manual', 'M/1')], [], today=date(2026, 11, 2))
    assert result['newest_cited'] is None and result['undated_sources'] == 1
    assert 'no reliable issue date' in result['notice']
    assert currency.build_currency([], []) is None


def test_corpus_date_ignores_future_typos(tmp_path):
    db = tmp_path / 'p.db'
    with sqlite3.connect(db) as conn:
        conn.execute('create table passages (id integer primary key, text text, metadata text)')
        for i, value in enumerate(['03/08/2026', '2019-01-01', 'Statutory Manual', '01/01/2099', None]):
            conn.execute('insert into passages values (?,?,?)', (i, 't', json.dumps({'date': value})))
    currency.corpus_as_of.cache_clear()
    assert currency.corpus_as_of(str(db)) == date(2026, 8, 3)


def test_prompt_carries_the_currency_instruction_only_when_given():
    info = currency.build_currency([chunk('01/03/2019', 'A/1')], [chunk('15/06/2022', 'B/2')], today=date(2026, 11, 2))
    with_check = format_prompt('limit?', [chunk('01/03/2019', 'A/1')], currency=info)
    assert (
        'CURRENCY CHECK' in with_check
        and '2022-06-15' in with_check
        and 'never say a provision is current' in with_check
    )
    assert 'CURRENCY CHECK' not in format_prompt('limit?', [chunk('01/03/2019', 'A/1')])


@pytest.mark.needs_index
def test_general_search_returns_currency_and_curated_search_does_not(monkeypatch):
    client = TestClient(module.app, headers={'X-Workspace-Session': 'a' * 32})
    ranked = [chunk('01/03/2019', f'A/{i}') for i in range(5)] + [chunk('15/06/2022', 'B/2', 'Newer rule')]
    seen = {}

    def fake(question, extra=0):
        seen['extra'] = extra
        return ranked

    monkeypatch.setattr(module, 'hybrid_search', fake)
    general = client.post(
        '/api/search', json={'question': 'What is the allowance for training travel?', 'policy': 'hybrid'}
    ).json()
    assert seen['extra'] == currency.EXTRA_CANDIDATES and len(general['sources']) == 5
    assert general['currency']['newer_related'][0]['circular_no'] == 'B/2'
    curated = client.post(
        '/api/search',
        json={'question': 'Is employer approval required for bank KYC?', 'policy': 'bank_kyc', 'as_of': '2025-04-03'},
    ).json()
    assert curated['currency'] is None
    assert client.get('/api/catalog').json()['corpus_as_of'] >= '2026-01-01'


def test_old_site_links_are_shown_on_the_current_official_site(monkeypatch):
    from epfo import official_links as links
    from epfo.official_links import download_url, official_links, official_url

    cdn = 'https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/'
    monkeypatch.setattr(links, '_links', lambda: (cdn, {'Y2024-2025/moved.pdf': '2025/09/moved-1.pdf'}))
    # Retired circular addresses open the matched EPFO CDN file, on either old host.
    for host in ('https://www.epfindia.gov.in', 'https://www.epfo.gov.in'):
        url = host + '/site_docs/PDFs/Circulars/Y2024-2025/moved.pdf'
        assert official_url(url) == cdn + '2025/09/moved-1.pdf' == download_url(url)
    # Without a match, the Internet Archive copy of the original address; downloads ask for the raw bytes.
    gone = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2009-2010/DEO_13.pdf'
    assert official_url(gone) == 'https://web.archive.org/web/' + gone
    assert download_url(gone) == 'https://web.archive.org/web/2024id_/' + gone
    assert links.is_archive_copy(official_url(gone)) and not links.is_archive_copy(cdn)
    assert official_url('http://epfindia.gov.in/x?y=1') == 'https://www.epfo.gov.in/x?y=1'
    assert official_url('https://www.epfindia.nic.in/a.pdf') == 'https://www.epfo.gov.in/a.pdf'
    # Other hosts, including the working file CDN, are untouched.
    cdn = 'https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/2025/09/a.pdf'
    assert official_url(cdn) == cdn and official_url(None) is None
    assert (
        official_url('https://example.org/www.epfindia.gov.in/a.pdf') == 'https://example.org/www.epfindia.gov.in/a.pdf'
    )
    meta = {
        'title': 'www.epfindia.gov.in',
        'english_pdf_link': 'https://www.epfindia.gov.in/a.pdf',
        'hindi_pdf_link': None,
    }
    assert official_links(meta) == {
        'title': 'www.epfindia.gov.in',
        'english_pdf_link': 'https://www.epfo.gov.in/a.pdf',
        'hindi_pdf_link': None,
    }


def test_search_results_carry_links_on_the_current_site(monkeypatch):
    client = TestClient(module.app, headers={'X-Workspace-Session': 'a' * 32})
    monkeypatch.setattr(
        module, 'hybrid_search', lambda question, extra=0: [chunk('01/03/2019', 'A/1')] + [chunk('15/06/2022', 'B/2')]
    )
    result = client.post('/api/search', json={'question': 'Allowance for training travel?', 'policy': 'hybrid'}).json()
    assert result['sources'][0]['metadata']['english_pdf_link'] == 'https://www.epfo.gov.in/A/1.pdf'


def test_the_shipped_link_map_points_only_at_official_uploads():
    import json

    from epfo.official_links import LINKS_FILE

    data = json.loads(LINKS_FILE.read_bytes())
    assert data['new_prefix'] == 'https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/'
    hosts = ('https://pmvbry.epfindia.gov.in/wp-content/uploads/', 'https://www.epfo.gov.in/wp-content/uploads/')
    for value in data['links'].values():
        path = next((value.removeprefix(h) for h in hosts if value.startswith(h)), value)
        assert path.endswith('.pdf') and path[:4].isdigit(), value


def test_a_link_on_the_sites_own_host_is_used_as_recorded(monkeypatch):
    from epfo import official_links as o

    full = 'https://pmvbry.epfindia.gov.in/wp-content/uploads/2025/09/B-1.pdf'
    monkeypatch.setattr(o, '_links', lambda: ('https://cdn.example/', {'Y1/A.pdf': '2025/09/A.pdf', 'Y1/B.pdf': full}))
    old = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y1/'
    assert o.official_url(old + 'B.pdf') == o.download_url(old + 'B.pdf') == full
    assert o.official_url(old + 'A.pdf') == 'https://cdn.example/2025/09/A.pdf'


@pytest.mark.parametrize(
    'answer, noted',
    [
        # Both sentences come from real answers.
        ('Interest stops [1]. No later circular or amendment supersedes this provision.', True),
        ('No other statutory or circular provision provides for interest on such accounts.', True),
        ('The 2024 SOP has not been superseded [2].', True),
        ('The rule is still in force.', True),
        ('ब्याज नहीं मिलता [1]। बाद का नियम वही है। कोई बाद का परिपत्र इसे नहीं बदलता।', True),
        ('Interest shall not be credited once the account is inoperative [1].', False),
        ('It is not confirmed whether the rule is still in force.', False),
        ('No later circular in these sources changes the rule.', False),
        ('No other document is required [3]. The SOP was amended in 2025 [2].', False),
        ('The Scheme came into force on 29 June 2026 [1].', False),
        ('The EPF Scheme 2026 is in force from 29 June 2026 [1].', False),
    ],
)
def test_a_claim_that_nothing_later_changes_the_rule_gets_a_note(answer, noted):
    assert bool(currency.later_change_note(answer)) is noted
    assert 'नोट' in currency.later_change_note('No later circular amends this.', 'Hindi')
