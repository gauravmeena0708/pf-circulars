import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from scripts import index_statutes as tool

SOURCE = {
    'file': 'scheme.pdf',
    'url': 'https://egazette.gov.in/WriteReadData/2026/1.pdf',
    'sha256': 'ab' * 32,
    'title': "Employees' Provident Funds Scheme, 2026",
    'short': 'EPF Scheme 2026',
    'number': 'G.S.R. 525(E)',
    'date': '29/06/2026',
}
ENGLISH = (
    '1. Short title, commencement and application. (1) This Scheme may be called the Employees Provident Funds '
    'Scheme, 2026. (2) It shall come into force on the date of its publication in the Official Gazette.'
)
HINDI = (
    'इस स्कीम का संक्षिप्त नाम कर्मचारी भविष्य निधि स्कीम है और यह राजपत्र में प्रकाशन की तिथि को प्रवृत्त होगी '
    'तथा यह उस स्थापना पर लागू होगी जिस पर संहिता का अध्याय लागू होता है।'
)


def test_every_source_has_an_official_address_a_hash_and_a_date():
    files = [source['file'] for source in tool.SOURCES]
    assert len(files) == len(set(files))
    for source in tool.SOURCES:
        assert source['url'].startswith(('https://egazette.gov.in/', 'https://www.indiacode.nic.in/'))
        assert len(source['sha256']) == 64 and int(source['sha256'], 16) >= 0
        day, month, year = source['date'].split('/')
        assert len(day) == 2 and len(month) == 2 and len(year) == 4


def test_english_pages_keep_their_page_number_and_source():
    added, counts = tool.passages(SOURCE, [(66, ENGLISH, 'native_text')])
    assert counts['pages_en'] == 1 and len(added) == 1
    text, meta = added[0]
    assert text.startswith('EPF Scheme 2026\n1. Short title')
    assert meta['page_number'] == 66 and meta['page_provenance'] == 'physical_pdf_page'
    assert meta['source_pdf'] == 'statutes/scheme.pdf' and meta['english_pdf_link'] == SOURCE['url']
    assert meta['date'] == '29/06/2026' and meta['circular_no'] == 'G.S.R. 525(E)'
    assert meta['language'] == 'en' and meta['extraction_method'] == 'native_text'


def test_hindi_pages_are_labelled_as_ocr():
    added, counts = tool.passages(SOURCE, [(2, HINDI, 'ocr_text')])
    assert counts['pages_hi'] == 1
    text, meta = added[0]
    assert text.startswith('EPF Scheme 2026 (Hindi, OCR)\n')
    assert meta['language'] == 'hi' and meta['extraction_method'] == 'ocr_text'


def test_unreadable_ocr_short_text_and_gazette_boilerplate_are_left_out():
    garbled = 'wt vad Sik aRl Hala sad Paani seat fedt afar ust sfihas waa ary feet fay adie anita ude RIT Wot'
    signature = 'Uploaded by Dte. of Printing at Government of India Press\nDigitally signed by SOMEONE\n'
    added, counts = tool.passages(
        SOURCE, [(1, garbled, 'ocr_text'), (2, 'Page 2', 'native_text'), (3, signature + ENGLISH, 'native_text')]
    )
    assert counts['chunks_skipped_unreadable_ocr'] == 1 and counts['pages_without_text'] == 1
    assert len(added) == 1 and 'Uploaded by' not in added[0][0] and 'Digitally signed' not in added[0][0]


def test_hindi_pages_are_told_apart_from_english_pages():
    assert tool.is_hindi(HINDI) and not tool.is_hindi(ENGLISH)
    assert not tool.is_hindi('THE GAZETTE OF INDIA : EXTRAORDINARY ' + HINDI[:20])


def test_a_download_with_another_hash_is_refused(tmp_path, monkeypatch):
    class Response:
        content = b'%PDF-1.7 not the recorded file'

        def raise_for_status(self):
            pass

    monkeypatch.setattr('requests.get', lambda *args, **kwargs: Response())
    with pytest.raises(ValueError, match='SHA-256'):
        tool.fetch(SOURCE, tmp_path)
    assert not (tmp_path / 'scheme.pdf').exists()


def test_a_local_copy_with_the_recorded_hash_is_used(tmp_path, monkeypatch):
    data = b'%PDF-1.7 the recorded file'
    (tmp_path / 'scheme.pdf').write_bytes(data)
    monkeypatch.setattr('requests.get', lambda *args, **kwargs: pytest.fail('should not download'))
    source = {**SOURCE, 'sha256': hashlib.sha256(data).hexdigest()}
    assert tool.fetch(source, tmp_path) == tmp_path / 'scheme.pdf'


def test_sources_already_indexed_are_recognised(tmp_path):
    path = tmp_path / 'passages.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('create table passages (id integer primary key, text text, metadata text)')
        db.execute('insert into passages values (0, ?, ?)', ('x', json.dumps({'source_pdf': 'statutes/scheme.pdf'})))
    assert 'statutes/scheme.pdf' in tool.indexed_sources(path)
