import json
import sqlite3

from scripts import index_hindi_circulars as tool

SITE = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2018-2019/'
HINDI = 'राजभाषा कार्यान्वयन समिति की बैठक के कार्यवृत्त को सभी कार्यालयों में अनुपालन के लिए भेजा जाता है और रिपोर्ट भेजने की कृपा करें'
GARBLED = "~ N c>ra-~, 3rrR-q-a- m Jn%w, c-le>iJ11a11, ~ ~ N 3fsd-lTa1 ~ct,hu{ ~ ~ 3-tR ~Rchc1-1 mitft cfiTlIT c#i'r .Filcrftc aj cfil"


def record(name, title='राजभाषा नीति', field='hindi_pdf_link'):
    return {'title': title, 'date': '01/02/2018', 'english_pdf_link': None, 'hindi_pdf_link': None, field: SITE + name}


def test_only_circulars_with_neither_file_nor_title_indexed_are_missing(tmp_path):
    db = tmp_path / 'passages.db'
    with sqlite3.connect(db) as out:
        out.execute('create table passages (id integer primary key, text text, metadata text)')
        meta = {'title': 'Held title', 'english_pdf_link': SITE + 'Held_1.pdf'}
        out.execute('insert into passages values (0, ?, ?)', ('text', json.dumps(meta)))
    names, titles, _ = tool.held_circulars(db)
    records = [
        record('held_1.pdf'),
        record('other.pdf', title='Held  Title'),
        record('software.exe'),
        record('new.pdf'),
    ]
    found = list(tool.missing_circulars(records, names, titles))
    assert [path for _, (path, _) in found] == ['circulars/y2018-2019/new.pdf']


def test_a_garbled_text_layer_gives_way_to_the_second_reading():
    assert tool.choose('text', None, GARBLED, (HINDI, 88, 25)) == (HINDI, 'ocr_text')
    # Neither reading is usable.
    assert tool.choose('text', None, GARBLED, (HINDI, 40, 25)) is None
    assert tool.choose('ocr_hin_eng', 35, HINDI, ('', 0, 0)) is None


def test_good_text_is_kept():
    assert tool.choose('text', None, HINDI, (HINDI, 90, 25)) == (HINDI, 'native_text')
    assert tool.choose('ocr_hin_eng', 85, HINDI, ('', 0, 0)) == (HINDI, 'ocr_text')


def test_passages_name_their_page_and_leave_out_copy_lists_and_repeats():
    pages = [(1, HINDI + '\nप्रतिलिपि:\n' + 'श्री राम कुमार के लिए ' * 10, 'ocr_text'), (2, HINDI, 'ocr_text')]
    keys = set()
    added, counts = tool.passages(record('new.pdf'), SITE + 'new.pdf', 2, pages, keys)
    assert len(added) == 1
    text, meta = added[0]
    assert text == f'राजभाषा नीति\n{HINDI}'
    assert (meta['page_number'], meta['page_provenance'], meta['total_pages']) == (1, 'physical_pdf_page', 2)
    assert meta['source_pdf'] == meta['hindi_pdf_link'] == SITE + 'new.pdf'
    assert 'english_pdf_link' not in meta
    assert counts['chunks_skipped_repeated'] == 1


def test_right_to_information_titles_are_recognised():
    assert tool.RTI.search('सूचना का अधिकार अधिनियम, 2005 के अंतर्गत सूचना उपलब्ध कराना')


def test_a_broken_hindi_character_map_gives_way_to_the_second_reading():
    broken = HINDI.replace('कार्यालयों', 'काया[लयɉ Ǒदã लȣ Įी')
    assert tool.is_prose(broken)
    assert tool.choose('text', None, broken, (HINDI, 88, 25)) == (HINDI, 'ocr_text')
    assert tool.choose('text', None, broken, ('', 0, 0)) is None


def test_personal_contact_details_are_left_out():
    pages = [(1, HINDI + ' मो. 9876543210', 'ocr_text'), (2, HINDI + ' someone@gmail.com', 'ocr_text')]
    added, counts = tool.passages(record('new.pdf'), SITE + 'new.pdf', 2, pages, set())
    assert added == [] and counts['chunks_skipped_contacts'] == 2
