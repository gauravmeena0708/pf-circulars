import json
import sqlite3
from contextlib import closing

import pytest

from scripts import add_missing_pages as tool

LINK = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2020-2021/One%20Two.pdf'
PATH = 'Circulars/Y2020-2021/One Two.pdf'
FIRST = 'The minor correction is a change that expands the name of the member without altering how it is spoken by all.'
SECOND = (
    'The major correction is to be approved by the officer in charge of the region after verification of the records.'
)
THIRD = 'The records of all such cases shall be kept for audit and may be examined by the committee on a regular basis.'


def _passages(tmp_path, rows):
    path = tmp_path / 'passages.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('create table passages (id integer primary key, text text not null, metadata text not null)')
        db.executemany(
            'insert into passages values (?, ?, ?)', [(i, t, json.dumps(m)) for i, (t, m) in enumerate(rows)]
        )
    return path


def _offline(tmp_path, pages, path=PATH):
    target = tmp_path / 'offline.sqlite'
    with closing(sqlite3.connect(target)) as db, db:
        db.execute('create table documents (id integer, rel_path text, total_pages integer, lang text)')
        db.execute('create table pages (doc_id, page_no, body, method, conf)')
        db.execute("insert into documents values (1, ?, ?, 'en')", (path, len(pages)))
        db.executemany('insert into pages values (1, ?, ?, ?, ?)', [(n, *page) for n, page in enumerate(pages, 1)])
    return target


def _meta(**extra):
    return {
        'english_pdf_link': LINK,
        'title': 'Profile  correction',
        'circular_no': 'WSU/2874/21',
        'date': '12/02/2021',
    } | extra


def _missing(tmp_path, rows, pages, **kwargs):
    return tool.missing_passages(_offline(tmp_path, pages, **kwargs), tool.indexed_circulars(_passages(tmp_path, rows)))


def test_only_the_missing_page_is_added_with_its_page_number(tmp_path):
    added, report = _missing(
        tmp_path, [(FIRST, _meta(page_number='1-2'))], [(FIRST, 'text', None), (SECOND, 'ocr_eng', 91.0)]
    )
    ((text, meta),) = added
    assert text == 'Profile correction\n' + SECOND
    assert (meta['page_number'], meta['page_provenance'], meta['total_pages']) == (2, 'physical_pdf_page', 2)
    assert meta['circular_no'] == 'WSU/2874/21' and meta['extraction_method'] == 'ocr_text'
    assert report['circulars_completed'] == 1 and report['chunks_already_held'] == 1


def test_a_second_run_adds_nothing(tmp_path):
    rows = [(FIRST, _meta())]
    pages = [(FIRST, 'text', None), (SECOND, 'text', None)]
    added, _ = _missing(tmp_path, rows, pages)
    (tmp_path / 'again').mkdir()
    assert _missing(tmp_path / 'again', rows + added, pages)[0] == []


def test_text_held_under_the_new_link_of_the_same_circular_is_not_repeated(tmp_path):
    curated = _meta(
        english_pdf_link='https://cdn.example/uploads/x-5.pdf', circular_no='No. WSU/2874/21', date='2021-02-12'
    )
    added, _ = _missing(
        tmp_path, [(FIRST, _meta()), (SECOND, curated)], [(FIRST, 'text', None), (SECOND, 'text', None)]
    )
    assert added == []


@pytest.mark.parametrize(
    'page,reason',
    [
        ((THIRD, 'ocr_eng', 41.0), 'pages_skipped_poor_scan'),
        (('1 23100075 3001951352 4480 ' * 12 + 'a b c d e f g h i j k l', 'text', None), 'chunks_skipped_figures'),
        (
            ('eae aR ofan sree fafa waa orate faye wre art srgad ' * 3, 'ocr_eng', 90.0),
            'chunks_skipped_unreadable_scan',
        ),
    ],
)
def test_unusable_pages_are_left_out_and_counted(tmp_path, page, reason):
    added, report = _missing(tmp_path, [(FIRST, _meta())], [(FIRST, 'text', None), page])
    assert added == [] and report[reason] == 1


def test_repeated_pages_are_added_once(tmp_path):
    added, report = _missing(
        tmp_path, [(FIRST, _meta())], [(SECOND, 'text', None), (THIRD, 'text', None), (SECOND, 'text', None)]
    )
    assert [m['page_number'] for _, m in added] == [1, 2] and report['chunks_skipped_repeated'] == 1


def test_circulars_that_are_not_indexed_are_reported_not_added(tmp_path):
    added, report = _missing(tmp_path, [(FIRST, _meta())], [(SECOND, 'text', None)], path='Circulars/other.pdf')
    assert added == [] and report['documents_not_in_index'] == 1


def test_old_gazette_notifications_are_left_to_their_own_indexer(tmp_path):
    link = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/OldCirculars_Notifications/GSR1_01011970.pdf'
    path = 'Circulars/OldCirculars_Notifications/GSR1_01011970.pdf'
    added, report = _missing(
        tmp_path,
        [(FIRST, _meta(english_pdf_link=link))],
        [(FIRST, 'text', None), (SECOND, 'text', None)],
        path=path,
    )
    assert added == [] and report['documents_left_to_old_notifications'] == 1


def test_hindi_text_counts_as_prose():
    assert tool.is_prose('सदस्य के नाम में परिवर्तन के लिए अधिकारी की स्वीकृति आवश्यक है')
    assert not tool.is_prose('RAHUL KUMAR DELHI NORTH OBC VENUE SCHOOL RAJESH SINGH ROHTAK')


def test_output_never_overwrites_the_input(tmp_path):
    with pytest.raises(ValueError, match='separate'):
        tool.build(tmp_path, tmp_path, [])


def test_a_second_run_does_not_extend_a_long_list(tmp_path):
    names = 'abcdefghijklmnopqrstuvwxy'
    lists = [' '.join(f'{a}{b}kumar' for b in names[:15]) for a in names]
    pages = [(FIRST, 'text', None), *((page, 'text', None) for page in lists)]
    added, report = _missing(tmp_path, [(FIRST, _meta())], pages)
    assert len(added) == tool.MAX_TABLE_CHUNKS and report['chunks_skipped_long_list'] == 5
    (tmp_path / 'again').mkdir()
    assert _missing(tmp_path / 'again', [(FIRST, _meta()), *added], pages)[0] == []


def test_a_second_run_does_not_add_a_shared_annexure_to_the_next_circular(tmp_path):
    other = _meta(english_pdf_link=LINK.replace('One%20Two', 'Other'), circular_no='WSU/9999/21')
    rows = [(FIRST, _meta()), (THIRD, other)]

    def missing(folder, rows):
        folder.mkdir()
        offline = _offline(folder, [(FIRST, 'text', None), (SECOND, 'text', None)])
        with closing(sqlite3.connect(offline)) as db, db:
            db.execute("insert into documents values (2, 'Circulars/Y2020-2021/Other.pdf', 2, 'en')")
            db.executemany("insert into pages values (2, ?, ?, 'text', null)", [(1, THIRD), (2, SECOND)])
        return tool.missing_passages(offline, tool.indexed_circulars(_passages(folder, rows)))[0]

    added = missing(tmp_path / 'one', rows)
    assert len(added) == 1
    assert missing(tmp_path / 'two', rows + added) == []


HINDI = 'लापता पेंशनभोगी के परिवार के अगले पात्र सदस्य को पारिवारिक पेंशन देने के संबंध में कार्यालय ज्ञापन की प्रति संलग्न है।'


def _reread(tmp_path, text, conf=88.0, count=40, path=PATH):
    target = tmp_path / 'poor_scans.sqlite'
    with closing(sqlite3.connect(target)) as db, db:
        db.execute(
            'create table pages (rel_path text, page_no integer, text text, conf real, words integer, error text)'
        )
        db.execute('insert into pages values (?, 2, ?, ?, ?, null)', (path, text, conf, count))
    return tool.reread_pages(target)


def _with_reread(tmp_path, text, meta=None, **kwargs):
    offline = _offline(tmp_path, [(FIRST, 'text', None), ('wat fas gwar', 'ocr_eng', 31.0)])
    held = tool.indexed_circulars(_passages(tmp_path, [(FIRST, meta or _meta())]))
    return tool.missing_passages(offline, held, _reread(tmp_path, text, **kwargs))


def test_a_poor_scan_uses_its_second_reading(tmp_path):
    ((text, meta),), report = _with_reread(tmp_path, HINDI)
    assert text.endswith(HINDI) and meta['page_number'] == 2 and meta['extraction_method'] == 'ocr_text'
    assert report['pages_read_again'] == 1


def test_a_second_reading_that_is_still_poor_is_not_used(tmp_path):
    added, report = _with_reread(tmp_path, HINDI, conf=45.0)
    assert added == [] and report['pages_skipped_poor_scan'] == 1


def test_right_to_information_papers_are_left_out_of_the_second_reading(tmp_path):
    added, report = _with_reread(tmp_path, HINDI, meta=_meta(title='Supply of information under RTI Act, 2005'))
    assert added == [] and report['pages_skipped_rti'] == 1


def test_words_that_contain_rti_are_not_right_to_information():
    assert not tool.RTI.search('Certificate for participation in sports, particulars')
    assert tool.RTI.search('HRM_RTI_1464.pdf') and tool.RTI.search('सूचना का अधिकार अधिनियम')


def test_the_copy_list_of_a_letter_is_cut_off(tmp_path):
    ((text, _),), _ = _with_reread(tmp_path, HINDI + '\n\nप्रतिलिपि:\n1. सभी अपर केंद्रीय भविष्य निधि आयुक्त\n2. मुख्य अभियंता')
    assert 'अभियंता' not in text and HINDI in text


def test_a_hindi_list_of_offices_is_not_prose():
    assert tool.is_prose(HINDI)
    assert not tool.is_prose('महासचिव स्टाफ फेडरेशन मुख्य अभियंता निजी सचिव प्रभारी अधिकारी आंचलिक प्रशिक्षण संस्थान')
