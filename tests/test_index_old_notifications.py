from scripts import index_old_notifications as tool

AMENDMENT = (
    "G.S.R. 1094. In exercise of the powers conferred by section 5 of the Employees' Provident Funds Act, 1952 "
    "(19 of 1952), the Central Government hereby makes the following Scheme further to amend the Employees' "
    "Provident Funds Scheme, 1952, namely: 1. This Scheme may be called the Employees' Provident Funds "
    '(Amendment) Scheme, 1974. 2. In paragraph 26 of the said Scheme, for the words "three months" the words '
    '"one month" shall be substituted.'
)
CONTINUATION = (
    'and the said paragraph shall be read as if the words so substituted had been there from the beginning, '
    'and every employee who is a member of the Fund shall be entitled to the benefit of this provision.'
)
SHIPPING = (
    'THE CONTROL OF SHIPPING (AMENDMENT) ACT, 1952. An Act further to amend the Control of Shipping Act, 1947. '
    'Be it enacted by Parliament as follows: this Act may be called the Control of Shipping (Amendment) Act.'
)


def test_file_names_give_number_date_and_title():
    assert tool.describe('GSR1069_23091980.pdf') == ('G.S.R. 1069', '23/09/1980', 'G.S.R. 1069 dated 23.09.1980')
    assert tool.describe('GSR1017_1018_22041969.pdf')[2] == 'G.S.R. 1017 and 1018 dated 22.04.1969'
    assert tool.describe('GSR1427_16091976_1428_21091976.pdf')[2] == (
        'G.S.R. 1427 dated 16.09.1976 and G.S.R. 1428 dated 21.09.1976'
    )
    assert tool.describe('SO1190E_27072006.pdf')[0] == 'S.O. 1190(E)'
    assert tool.describe('GSR312 _05031960.pdf')[1] == '05/03/1960'
    assert tool.describe('SO746_22032001_Old.pdf')[0] == 'S.O. 746'
    assert tool.describe('ACT_401973_06091973.pdf') == (
        'Act No. 40 of 1973',
        '06/09/1973',
        'Act No. 40 of 1973 (assented 06.09.1973)',
    )
    assert tool.describe('GSR768_051965.pdf')[1] is None


def test_files_that_are_not_notifications_are_left_out():
    for name in ('FBD_EmpanelAdovcates.pdf', 'HRM6_PS_Snrty_41505.pdf', 'Thumbs.db'):
        assert tool.describe(name) is None


def test_the_amending_instrument_is_named_before_the_one_it_amends():
    assert tool.subject(AMENDMENT) == "Employees' Provident Funds (Amendment) Scheme, 1974"
    assert tool.subject('Employees Provident Funds and Miscellaneous Pro- visions Act, 1952') == (
        'Employees Provident Funds and Miscellaneous Provisions Act, 1952'
    )
    assert tool.subject(SHIPPING) is None


def test_other_notices_in_the_same_gazette_are_left_out(tmp_path):
    path = tmp_path / 'GSR1094_26091974.pdf'
    path.write_bytes(b'%PDF-1.4 test')
    pages = [(1, SHIPPING, 'native_text'), (2, f'{AMENDMENT}\n\n{CONTINUATION}', 'ocr_text')]
    added, counts = tool.passages(path, path.name, pages, set())
    texts = [text for text, _ in added]
    assert counts['chunks_skipped_other_notices'] >= 1
    assert not any('Shipping' in text for text in texts)
    assert any('paragraph 26' in text for text in texts)
    meta = added[0][1]
    assert meta['title'] == "Employees' Provident Funds (Amendment) Scheme, 1974: G.S.R. 1094 dated 26.09.1974"
    assert meta['date'] == '26/09/1974' and meta['page_number'] == 2
    assert meta['page_provenance'] == 'physical_pdf_page' and meta['extraction_method'] == 'ocr_text'
    assert meta['english_pdf_link'].endswith('/Circulars/OldCirculars_Notifications/GSR1094_26091974.pdf')


def test_a_relevant_run_continues_until_another_instrument_is_named(tmp_path):
    path = tmp_path / 'GSR1_01011970.pdf'
    path.write_bytes(b'%PDF-1.4 test')
    pages = [(1, AMENDMENT, 'native_text'), (2, CONTINUATION, 'native_text'), (3, SHIPPING, 'native_text')]
    added, _ = tool.passages(path, path.name, pages, set())
    assert sorted({meta['page_number'] for _, meta in added}) == [1, 2]


def test_repeated_chunks_are_added_once(tmp_path):
    path = tmp_path / 'GSR1_01011970.pdf'
    path.write_bytes(b'%PDF-1.4 test')
    held = set()
    first, _ = tool.passages(path, path.name, [(1, AMENDMENT, 'native_text')], held)
    again, counts = tool.passages(path, path.name, [(1, AMENDMENT, 'native_text')], held)
    assert first and not again and counts['chunks_skipped_repeated'] >= 1


def test_the_reading_with_more_sentences_wins():
    noise = "~~ '1;1 .:- -- ~.,., ~-- ; '. -..; tft ~ f ~,... iEI1~~ litnr.r tt~"
    assert tool.readability(AMENDMENT) > tool.readability(noise)


def test_a_page_keeps_its_own_text_unless_tesseract_reads_clearly_better():
    noise = "~~ '1;1 .:- -- ~.,., ~-- ; '. tft ~ f ~,... iEI1~~ litnr.r tt~"
    slightly_more = AMENDMENT + ' the said Scheme'
    pages = tool.choose([(1, AMENDMENT, slightly_more), (2, noise, AMENDMENT)])
    assert pages == [(1, AMENDMENT, 'native_text'), (2, AMENDMENT, 'ocr_text')]


def test_a_notification_is_not_titled_as_the_act_it_is_made_under(tmp_path):
    path = tmp_path / 'GSR449_30051983.pdf'
    path.write_bytes(b'%PDF-1.4 test')
    text = (
        "G.S.R. 449. In exercise of the powers conferred by section 7 of the Employees' Provident Funds and "
        'Miscellaneous Provisions Act, 1952, the Central Government hereby directs that the provisions of the '
        'said Act shall apply to every establishment engaged in the business of the said industry.'
    )
    added, _ = tool.passages(path, path.name, [(1, text, 'native_text')], set())
    assert added[0][1]['title'] == (
        "G.S.R. 449 dated 30.05.1983 (Employees' Provident Funds and Miscellaneous Provisions Act, 1952)"
    )
