import hashlib
import json

import pytest

from scripts import recover_official_urls as rec


class Site:
    """Stands in for the CDN: {file name: md5}; everything else is refused with 403."""

    def __init__(self, files):
        self.files, self.asked = files, []

    def head(self, url):
        name = rec.unquote(url.rsplit('/', 1)[-1])
        self.asked.append(name)
        return (200, self.files[name], 10, None) if name in self.files else (403, None, None, None)


def test_names_follow_wordpress():
    assert rec.wordpress_stem('My File(1).PDF') == 'My-File1'
    assert rec.wordpress_stem('NDC_1(3)2009_Gen.Corr._3613.pdf') == 'NDC_132009_Gen.Corr_._3613'
    assert rec.wordpress_stem('HRD1(34)20147th CPCVol.IIPt.I_89.pdf') == 'HRD13420147th-CPCVol.IIPt_.I_89'
    assert rec.wordpress_stem('CAIU_DefaultEstb_.pdf') == 'CAIU_DefaultEstb_'


def test_recent_files_are_also_looked_for_in_later_folders_under_their_own_name():
    urls = rec.attempts('Circulars/Y2026-2027/Tippan&Note 1.pdf', 0)
    assert rec.CDN + '2025/09/TippanNote-1.pdf' in urls
    assert rec.CDN + '2026/12/Tippan%26Note%201.pdf' in urls
    assert all('/2025/09/' in u for u in rec.attempts('Circulars/Y2012-2013/A.pdf', 0))


def test_a_missing_plain_name_does_not_end_the_search(db):
    b = hashlib.md5(b'b').hexdigest()
    site = Site({'B-3.pdf': b, 'EPFAT.pdf': 'known'})
    rec.probe(db, site, numbers=0)
    assert b in rec.online_md5(db)
    assert 'B-4.pdf' not in site.asked and not any(name.startswith('A') for name in site.asked)


def test_misses_are_not_recorded_when_the_cdn_stops_answering(db):
    with pytest.raises(rec.Stopped):
        rec.probe(db, Site({}), numbers=0)
    assert db.execute('select count(*) from urls where status = 403').fetchone() == (0,)


@pytest.fixture
def db(tmp_path):
    db = rec.connect(tmp_path / 'cache.sqlite')
    for path in ('Circulars/Y2010-2011/A.pdf', 'Circulars/YOld Circulars/A.pdf', 'Circulars/Y2011-2012/B.pdf'):
        content = b'a' if path.endswith('A.pdf') else b'b'
        db.execute(
            'insert into files values (?,?,?,?,?)',
            (path, 1, 0, hashlib.sha256(content).hexdigest(), hashlib.md5(content).hexdigest()),
        )
    rec.save_url(db, rec.cdn_url('A-2.pdf'), (200, hashlib.md5(b'a').hexdigest(), 1, None), 'name')
    yield db
    db.close()


def confirmation(db, url, content, matches):
    db.execute('insert into confirmations values (?,?,?,?)', (url, hashlib.sha256(content).hexdigest(), matches, ''))


def test_report_counts_every_copy_of_a_file_found_online(db, tmp_path):
    rec.report(db, tmp_path)
    summary = json.loads((tmp_path / 'url_coverage.json').read_text(encoding='utf8'))
    assert summary['files_by_status'] == {'FINGERPRINT_MATCH': 2, 'UNRESOLVED': 1}
    assert summary['unique_files_by_status'] == {'FINGERPRINT_MATCH': 1, 'UNRESOLVED': 1}
    sample = (tmp_path / 'url_matches_sample.csv').read_text(encoding='utf8')
    assert 'Circulars/Y2011-2012/B.pdf' in sample and 'FINGERPRINT_MATCH' in sample
    assert summary['folders']['Y2010-2011'] == {'files': 1, 'FINGERPRINT_MATCH': 1, 'unique_online': 1}


def test_only_a_downloaded_file_is_verified(db):
    sha_a = hashlib.sha256(b'a').hexdigest()
    assert rec.statuses(db)[sha_a][0] == 'FINGERPRINT_MATCH'
    confirmation(db, rec.cdn_url('A-2.pdf'), b'a', 1)
    assert rec.statuses(db)[sha_a][:2] == ('VERIFIED_EXACT_HASH', rec.cdn_url('A-2.pdf'))


def test_a_failed_download_check_overrides_the_fingerprint(db):
    sha_a, md5_a = hashlib.sha256(b'a').hexdigest(), hashlib.md5(b'a').hexdigest()
    confirmation(db, rec.cdn_url('A-2.pdf'), b'other', 0)
    state, _, note = rec.statuses(db)[sha_a]
    assert state == 'AMBIGUOUS' and 'SHA-256' in note
    assert md5_a not in rec.online_md5(db)  # so the search goes on
    rec.save_url(db, rec.cdn_url('A-3.pdf'), (200, md5_a, 1, None), 'name')
    assert rec.statuses(db)[sha_a][:2] == ('FINGERPRINT_MATCH', rec.cdn_url('A-3.pdf'))


def test_an_error_page_is_not_taken_for_a_failed_check(db):
    class Refusing:
        def ask(self, method, url):
            return type('Response', (), {'status_code': 403, 'content': b'denied'})

    rec.confirm(db, Refusing())
    assert db.execute('select count(*) from confirmations').fetchone() == (0,)


def test_a_403_is_reported_as_an_answer_and_not_as_absence(db):
    sha_b = hashlib.sha256(b'b').hexdigest()
    assert rec.statuses(db)[sha_b] == ('UNRESOLVED', '', 'no name asked yet')
    rec.save_url(db, rec.cdn_url('B.pdf'), (403, None, None, None), 'name')
    assert rec.statuses(db)[sha_b] == ('UNRESOLVED', '', 'names asked: 1 answered 403 (cdn)')


def test_same_name_with_other_bytes_is_never_verified_by_name_or_look(db):
    sha_b = hashlib.sha256(b'b').hexdigest()
    url = rec.cdn_url('B-1.pdf')
    rec.save_url(db, url, (200, 'something else', 1, None), 'name')
    assert rec.statuses(db)[sha_b][0] == 'AMBIGUOUS'
    db.execute('insert into comparisons values (?,?,?,?,?,?)', (sha_b, url, 0, 1, '["too little text"]', ''))
    assert rec.statuses(db)[sha_b][0] == 'HIGH_CONFIDENCE_CANDIDATE'


def test_only_the_issuers_upload_links_are_taken():
    html = '''<a href="/wp-content/uploads/2025/09/A%20b.pdf?x=1">a</a> <a href="https://example.org/c.pdf">c</a>
    <a href="https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/2026/12/d.pdf">d</a>
    <a href="https://pmvbry.epfindia.gov.in/wp-content/uploads/2025/09/e.pdf">e</a>
    <a href="https://notepfindia.gov.in/wp-content/uploads/2025/09/f.pdf">f</a>'''
    assert rec.pdf_links(html, rec.SITE) == {
        rec.SITE + 'wp-content/uploads/2025/09/A%20b.pdf',
        rec.CDN + '2026/12/d.pdf',
        rec.SITE_FILES + '2025/09/e.pdf',  # never moved to the CDN's host: the CDN may refuse it
    }
    assert rec.alternates(rec.SITE_FILES + '2025/09/e.pdf') == [rec.CDN + '2025/09/e.pdf']


def test_checked_downloads_from_elsewhere_are_taken_over(db, tmp_path):
    sha_b, url = hashlib.sha256(b'b').hexdigest(), rec.SITE_FILES + '2025/09/B-1.pdf'
    rows = [
        {'url': url, 'status': 200, 'final': url, 'sha': sha_b},
        {'url': 'https://example.org/wp-content/uploads/B.pdf', 'status': 200, 'final': url, 'sha': sha_b},
        {'url': rec.CDN + '2025/09/B.pdf', 'status': 403, 'final': rec.CDN + '2025/09/B.pdf', 'sha': sha_b},
    ]
    file = tmp_path / 'e.jsonl'
    file.write_text('\n'.join(map(json.dumps, rows)), encoding='utf8')
    rec.evidence(db, file=file)
    assert db.execute('select url from confirmations').fetchall() == [(url,)]
    assert rec.statuses(db)[sha_b][:2] == ('VERIFIED_EXACT_HASH', url)
    assert hashlib.md5(b'b').hexdigest() in rec.online_md5(db)


def test_a_file_on_the_sites_own_host_is_verified_by_download_and_never_by_size(db):
    class Files:
        def ask(self, method, url, **options):
            return type('Response', (), {'status_code': 200, 'content': b'b' if url.endswith('B.pdf') else b'x'})

    for name in ('B.pdf', 'C.pdf'):
        rec.save_url(db, rec.SITE_FILES + '2025/09/' + name, (200, '1-64cb', 1, None), 'name')
    rec.confirm_by_size(db, Files())
    assert db.execute('select url, matches from confirmations order by url').fetchall() == [
        (rec.SITE_FILES + '2025/09/B.pdf', 1),
        (rec.SITE_FILES + '2025/09/C.pdf', 0),
    ]
