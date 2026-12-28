import json
import sqlite3

import pymupdf
import pytest

from scripts import backfill_archive, ocr_local_circulars
from scripts.build_archive import supplement_readings

BODY = 'The office shall verify the documents and record the date of the receipt of this application.'


def test_ocr_default_includes_pages_after_thirty_and_counts_blank_pages(tmp_path, monkeypatch):
    path = tmp_path / 'test.pdf'
    with pymupdf.open() as pdf:
        for number in range(1, 33):
            page = pdf.new_page(width=700, height=150)
            if number != 2:
                page.insert_text((30, 50), f'{number} {BODY}')
        pdf.save(path)
    monkeypatch.setattr(ocr_local_circulars, 'ocr_image', lambda *_: '')
    record = ocr_local_circulars.read_pdf(path)
    assert record['pages_indexed'] == 31 and record['total_pages'] == 32
    assert record['pages'][1] == '' and record['pages'][-1].startswith('32 ')
    assert len(ocr_local_circulars.read_pdf(path, max_pages=5)['pages']) == 5
    with pytest.raises(ValueError):
        ocr_local_circulars.read_pdf(path, max_pages=0)


@pytest.mark.parametrize(
    'suffix',
    ['RTI reply', 'Contact 98765 43210', 'ABCDF1234Z', 'test@example.org', 'Roll number', '\nCopy to: all'],
)
def test_private_or_distribution_pages_are_held(suffix):
    assert backfill_archive.reason(BODY + ' ' + suffix, 'text', None)


def test_archive_supplement_preserves_gaps_and_refuses_stale_sources(tmp_path):
    path = tmp_path / 'Circulars/old/test.pdf'
    path.parent.mkdir(parents=True)
    path.touch()
    db = sqlite3.connect(':memory:')
    db.execute('create table documents(id, rel_path, total_pages, size, mtime)')
    db.execute("insert into documents values (1, 'Circulars/old/test.pdf', 5, 0, ?)", (path.stat().st_mtime,))
    db.execute('create table pages(doc_id, page_no, body, method, conf)')
    db.executemany(
        'insert into pages values (1, ?, ?, ?, ?)',
        [
            (1, BODY, 'text', None),
            (2, BODY + ' RTI', 'text', None),
            (3, BODY, 'ocr_eng', 30),
            (4, BODY, 'ocr_hin_eng', 80),
            (5, BODY, 'text', None),
        ],
    )
    url = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/old/test.pdf#annexure.pdf'
    records = [{'english_pdf_link': url, 'date': '01/01/2020'}]
    original = dict(ocr_content=BODY, pages_indexed=1, total_pages=5, source='offline_index')
    texts = {url: original}
    second = {('circulars/old/test.pdf', 4): BODY + ' reread'}
    output, report = backfill_archive.collect(tmp_path, db, records, texts, second)
    assert report['stats']['pages_added'] == 2
    supplement_readings(texts, json.loads(json.dumps(output)))
    assert texts[url]['pages_indexed'] == 3
    assert [p['page_number'] for p in texts[url]['pages']] == [1, 4, 5]
    assert 'reread' in texts[url]['ocr_content'] and 'RTI' not in texts[url]['ocr_content']
    assert original['ocr_content'] == BODY
    texts[url] = dict(original, ocr_content='Updated source')
    supplement_readings(texts, output)
    assert texts[url]['ocr_content'] == 'Updated source'
    db.execute('update documents set total_pages=6')
    assert not backfill_archive.collect(tmp_path, db, records, {url: original}, second)[0]
    db.close()
