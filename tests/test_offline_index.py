"""Offline circular index: letterhead removal, scanning, the OCR queue, search and the pf-circular export."""

import json
from pathlib import Path

import pymupdf
import pytest

from epfo import offline_index as oi

LETTER = """For Web Circulation Only
Start vfacy Pape der
Employees' Provident Fund Organisation
(TH We Tent Hares, ATA ATT)
(Ministry of Labour & Employment, Govt, Of India)
Wer aratera/Head Office
Bhavishya Nidhi Bhawan, 14-Bhikaiji Cama Place, New Delhi-1 10066
No. WSU/2019/TDS/2358 Dated: 12.06.2019
To,
All Addl. CPFCs (Zones)
Subject: Deduction of TDS on PF withdrawals - reg.
Sir,
The provisions of section 192A apply to withdrawals before five years of service."""


def test_letterhead_is_cut_at_the_reference_line():
    out = oi.strip_letterhead(LETTER)
    assert out.startswith('No. WSU/2019/TDS/2358')
    assert 'Bhikaiji' not in out and 'vfacy' not in out
    assert 'section 192A' in out


def test_without_a_boundary_only_letterhead_and_noise_lines_go():
    text = "Employees' Provident Fund Organisation\nafasr fare vas, ag fest\n%$# @@ !!\nRecovery of arrear dues was reviewed in the meeting."
    out = oi.strip_letterhead(text)
    assert out == 'Recovery of arrear dues was reviewed in the meeting.'


def test_real_sentences_above_the_reference_line_are_kept():
    body = 'The recovery of arrear dues was reviewed in the meeting.\nNo. RRC/1 dated 2016\nBody of the circular.'
    assert oi.strip_letterhead(body) == body


def test_hindi_text_is_not_treated_as_noise():
    assert not oi.garbage_line('कर्मचारी भविष्य निधि संगठन')
    assert oi.garbage_line('afasr fare vas, ag fest-110066 ~~ ##')


def make_pdf(path, pages):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text, fontsize=11)
    document.save(path)


@pytest.fixture
def site(tmp_path):
    root = tmp_path / 'site'
    folder = root / 'Circulars/Y2016-2017'
    folder.mkdir(parents=True)
    body = 'No. RRC/8093 Dated 23.06.2016\nRecovery of arrear dues: cases are not immediately realisable (NIR) when stayed.'
    make_pdf(
        folder / 'RRC_RecArrearDues_8093.pdf',
        [
            body,
            'Page two text about instalment cases and closed establishments whose whereabouts are not known to the office.',
        ],
    )
    make_pdf(folder / 'Scanned_1.pdf', ['', '', '', '', '', '', ''])  # seven image-only pages
    make_pdf(folder / 'RRC_RecArrearDues_8093_Hindi.pdf', [''])
    rows = [
        dict(
            sr_no=1,
            subject='Recovery of Arrear Dues',
            ref_no='RRC/General/Misc./2015-16/8093',
            cir_date='2016-06-24',
            doc_type='OTHERS',
            division='Recovery',
            sub_division='',
            link_eng='RRC_RecArrearDues_8093.pdf',
            link_hindi='RRC_RecArrearDues_8093_Hindi.pdf',
            financial_year='2016-2017',
        )
    ]
    db = oi.connect(tmp_path / 'idx.sqlite')
    stats = oi.scan(db, root, rows, ocr_pages=5, log=lambda *_: None)
    return root, db, stats


def test_scan_reads_text_layers_and_queues_only_the_first_scanned_pages(site):
    root, db, stats = site
    assert stats['files'] == 3 and stats['text_pages'] == 2
    queue = db.execute(
        'select d.filename, q.page_no, q.lang from ocr_queue q join documents d on d.id=q.doc_id'
    ).fetchall()
    scanned = sorted(p for f, p, _ in queue if f == 'Scanned_1.pdf')
    assert scanned == [1, 2, 3, 4, 5]
    assert ('RRC_RecArrearDues_8093_Hindi.pdf', 1, 'eng+hin') in queue
    hindi = db.execute("select lang, english_twin from documents where filename like '%Hindi%'").fetchone()
    assert hindi == ('hi', 'RRC_RecArrearDues_8093.pdf')
    assert db.execute("select ocr_skipped from documents where filename='Scanned_1.pdf'").fetchone()[0] == 2


def test_rescan_skips_unchanged_files(site):
    root, db, _ = site
    again = oi.scan(db, root, [], log=lambda *_: None)
    assert again['unchanged'] == 3 and again['new'] == 0


def test_search_returns_the_full_local_path_and_page(site):
    root, db, _ = site
    hits = oi.search(db, 'not immediately realisable', root)
    assert len(hits) == 1
    hit = hits[0]
    assert hit['subject'] == 'Recovery of Arrear Dues' and hit['page'] == 1
    assert hit['path'].endswith('RRC_RecArrearDues_8093.pdf') and str(root.name) in hit['path']
    assert oi.search(db, 'instalment', root, year_from=2017) == []


def test_ocr_queue_records_pages_and_resumes(site, monkeypatch):
    root, db, _ = site
    db.execute("update ocr_queue set lang = 'hin+eng' where lang = 'eng+hin'")  # queued before the order was changed
    db.commit()
    db.close()
    calls = []

    def fake_ocr(path, page_no, lang, dpi=250):
        calls.append((path.name, page_no, lang))
        return f'Scanned page {page_no} text about EDLI assurance', 88.0

    monkeypatch.setattr(oi, 'ocr_page', fake_ocr)
    first = oi.ocr_queue(root.parent / 'idx.sqlite', root, limit=2, log=lambda *_: None)
    rest = oi.ocr_queue(root.parent / 'idx.sqlite', root, log=lambda *_: None)
    assert first['done'] == 2 and rest['done'] == 4 and len(set(calls)) == 6
    assert {lang for name, _, lang in calls if 'Hindi' in name} == {'eng+hin'}
    db = oi.connect(root.parent / 'idx.sqlite')
    assert db.execute('select count(*) from ocr_queue').fetchone()[0] == 0
    assert [h['method'] for h in oi.search(db, 'EDLI assurance', root)] == ['ocr_eng']


def test_export_updates_pf_circular_shards(site, tmp_path):
    root, db, _ = site
    repo = tmp_path / 'pf-circular'
    (repo / 'data').mkdir(parents=True)
    url = oi.URL_BASE + 'Y2016-2017/RRC_RecArrearDues_8093.pdf'
    (repo / 'data/index-2016-2017.json').write_text(
        json.dumps({url: {'ocr_content': 'old', 'pages_indexed': '1', 'total_pages': '2'}}), encoding='utf-8'
    )
    (repo / 'data/circulars-2016-2017.json').write_text(json.dumps([{'english_pdf_link': url}]), encoding='utf-8')
    stats = oi.export_pf_circular(db, repo, max_pages=5, log=lambda *_: None)
    assert stats['updated'] == 1
    record = json.loads((repo / 'data/index-2016-2017.json').read_text(encoding='utf-8'))[url]
    assert 'not immediately realisable' in record['ocr_content'] and record['pages_indexed'] == '2'
    assert record['source'] == 'offline_index'


@pytest.mark.parametrize('limit,expected', [(None, 7), (5, 5)])
def test_export_all_pages_by_default_and_allow_an_explicit_limit(site, tmp_path, limit, expected):
    _, db, _ = site
    path = tmp_path / 'data/index-test.json'
    path.parent.mkdir()
    rel = 'Circulars/Y2016-2017/RRC_RecArrearDues_8093.pdf'
    url = oi.URL_BASE + rel.split('/', 1)[1]
    path.write_text(json.dumps({url: {}}))
    doc = db.execute('select id from documents where rel_path=?', (rel,)).fetchone()[0]
    db.execute('update documents set total_pages=7 where id=?', (doc,))
    for n in range(3, 8):
        oi.add_page(db, doc, n, f'Page {n}', 'text', None, None)
    stats = oi.export_pf_circular(db, tmp_path, **({} if limit is None else {'max_pages': limit}))
    reading = json.loads(path.read_bytes())[url]
    assert reading['pages'][-1] == f'Page {expected}'
    assert int(reading['pages_indexed']) == expected
    assert stats['partial'] == (expected < 7)


def test_plain_words_become_an_and_query_and_syntax_passes_through():
    assert oi.fts_query('recovery dues') == '"recovery" "dues"'
    assert oi.fts_query('"arrear dues" OR NIR') == '"arrear dues" OR NIR'


def test_thin_text_over_a_scan_is_also_ocred_and_the_longer_text_kept(tmp_path, monkeypatch):
    root = tmp_path / 'site'
    folder = root / 'Circulars/Y2023-2024'
    folder.mkdir(parents=True)
    document = pymupdf.open()
    page = document.new_page()
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80), 0)
    pix.clear_with(255)
    page.insert_image(page.rect, pixmap=pix)
    page.insert_text(
        (72, 72), 'Subject: Clarification on pay fixation on grant of NFU in the cadre of AO/EO - regarding.'
    )
    document.save(folder / 'NFU_scan.pdf')
    db_path = tmp_path / 'idx.sqlite'
    db = oi.connect(db_path)
    stats = oi.scan(db, root, [], log=lambda *_: None)
    assert stats['text_pages'] == 1 and stats['queued'] == 1
    db.close()
    body = 'Subject: Clarification on pay fixation. The matter has been examined with Audit Division; Rule 13 of CCS(RP) Rules applies.'
    monkeypatch.setattr(oi, 'ocr_page', lambda *a, **k: (body, 90.0))
    oi.ocr_queue(db_path, root, log=lambda *_: None)
    db = oi.connect(db_path)
    rows = db.execute('select method, body from pages').fetchall()
    assert rows == [('ocr_eng', body)]


def test_export_keeps_longer_old_text_when_old_page_count_is_unknown(site, tmp_path):
    root, db, _ = site
    repo = tmp_path / 'pf-circular'
    (repo / 'data').mkdir(parents=True)
    url = oi.URL_BASE + 'Y2016-2017/RRC_RecArrearDues_8093.pdf'
    old = {'ocr_content': 'x' * 5000}
    (repo / 'data/index-2016-2017.json').write_text(json.dumps({url: old}), encoding='utf-8')
    stats = oi.export_pf_circular(db, repo, log=lambda *_: None)
    assert stats['kept'] == 1


def test_requeue_queues_ocred_and_skipped_pages(site, monkeypatch):
    root, db, _ = site
    db.execute('delete from ocr_queue')
    db.execute(
        "insert into pages (body, subject, doc_id, page_no, method, conf) values ('old', '', "
        "(select id from documents where filename='Scanned_1.pdf'), 1, 'ocr_eng', 80)"
    )
    stats = oi.requeue(db, root, log=lambda *_: None)
    queued = db.execute(
        "select q.page_no, q.priority from ocr_queue q join documents d on d.id=q.doc_id where d.filename='Scanned_1.pdf' "
        'order by q.page_no'
    ).fetchall()
    assert [p for p, _ in queued] == [1, 2, 3, 4, 5, 6, 7]
    assert queued[5][1] > queued[4][1], 'pages beyond the first five come later'
    assert stats['ocr_again'] == 1 and stats['never_ocred'] >= 6
    assert db.execute("select ocr_skipped from documents where filename='Scanned_1.pdf'").fetchone()[0] == 0


def test_the_command_takes_its_folder_from_the_environment(tmp_path, monkeypatch, capsys):
    from scripts import offline_index as cli

    monkeypatch.setattr(cli, 'load_dotenv', lambda: None)
    monkeypatch.delenv('OFFLINE_INDEX_ROOT', raising=False)
    with pytest.raises(SystemExit):
        cli.main(['status'])
    assert 'OFFLINE_INDEX_ROOT' in capsys.readouterr().err
    monkeypatch.setenv('OFFLINE_INDEX_ROOT', str(tmp_path))
    assert cli.main(['status']) == 0
    assert (tmp_path / cli.DEFAULT_DB_NAME).exists()


def test_a_long_document_does_not_push_other_documents_out_of_the_results(tmp_path):
    folder = tmp_path / 'site/Circulars/Y2020-2021'
    folder.mkdir(parents=True)
    filler = 'This circular explains the general office procedure for records, registers and returns in detail.'
    make_pdf(folder / 'Long.pdf', [f'gratuity gratuity gratuity gratuity {filler}'] * 30)
    for name in ('Short_a.pdf', 'Short_b.pdf'):
        make_pdf(folder / name, [f'gratuity {filler}\n{filler}\n{filler}'])
    db = oi.connect(tmp_path / 'idx.sqlite')
    oi.scan(db, tmp_path / 'site', [], log=lambda *_: None)
    hits = oi.search(db, 'gratuity', tmp_path / 'site', limit=3)
    assert [Path(hit['path']).name for hit in hits][0] == 'Long.pdf'
    assert {Path(hit['path']).name for hit in hits} == {'Long.pdf', 'Short_a.pdf', 'Short_b.pdf'}
    assert all('[gratuity]' in hit['snippet'] for hit in hits)
    assert len(oi.search(db, 'gratuity', tmp_path / 'site', limit=2)) == 2


def test_export_refreshes_stored_page_texts_and_keeps_later_pages(site, tmp_path):
    root, db, _ = site
    repo = tmp_path / 'pf-circular'
    (repo / 'data').mkdir(parents=True)
    url = oi.URL_BASE + 'Y2016-2017/RRC_RecArrearDues_8093.pdf'
    old = {'ocr_content': 'old', 'pages_indexed': '1', 'pages': ['old one', 'old two', 'page three']}
    path = repo / 'data/index-2016-2017.json'
    path.write_text(json.dumps({url: old}), encoding='utf-8')
    oi.export_pf_circular(db, repo, log=lambda *_: None)
    pages = json.loads(path.read_text(encoding='utf-8'))[url]['pages']
    assert 'not immediately realisable' in pages[0] and 'instalment cases' in pages[1]
    assert pages[2] == 'page three'
