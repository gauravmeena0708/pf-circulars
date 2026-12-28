import pymupdf
import pytest

from scripts import pdf_equivalence as pe

BODY = (
    'The Central Government has approved the rate of interest for the members of the Provident Fund for the year '
    '{year}. The interest at {rate} per cent shall be credited under paragraph 60 of the Scheme with effect from '
    '01.04.{year}. The offices shall not deduct any amount above Rs. 15,000 from the claims settled before this date '
    'and shall submit the return in the prescribed form to the Head Office without delay for further action.'
)


def make(path, year='2023', rate='8.15', title='Interest', pages=1):
    with pymupdf.open() as pdf:
        for _ in range(pages):
            page = pdf.new_page()
            page.insert_textbox((60, 80, 540, 700), BODY.format(year=year, rate=rate), fontsize=12)
        pdf.set_metadata({'title': title})
        pdf.save(path)
    return path


def no_ocr(path, page):
    raise AssertionError('a text layer is there')


def test_repackaged_copy_is_equivalent(tmp_path):
    a, b = make(tmp_path / 'a.pdf'), make(tmp_path / 'b.pdf', title='Other metadata')
    assert a.read_bytes() != b.read_bytes()
    assert pe.compare_pdfs(a, b, no_ocr) == {'equivalent': True, 'looks_alike': True, 'reasons': []}


@pytest.mark.parametrize('change', [{'year': '2024'}, {'rate': '8.25'}])
def test_another_year_or_rate_is_not_equivalent(tmp_path, change):
    result = pe.compare_pdfs(make(tmp_path / 'a.pdf'), make(tmp_path / 'b.pdf', **change), no_ocr)
    assert not result['equivalent']
    assert any('numbers or operative words differ' in r for r in result['reasons'])


def test_other_page_count_is_not_equivalent(tmp_path):
    assert not pe.compare_pdfs(make(tmp_path / 'a.pdf'), make(tmp_path / 'b.pdf', pages=2), no_ocr)['equivalent']


def test_same_picture_without_readable_text_stays_a_candidate(tmp_path):
    for name in 'ab':
        with pymupdf.open() as pdf:
            pdf.new_page().draw_rect((100, 100, 300, 300), fill=(0, 0, 0))
            pdf.set_metadata({'title': name})
            pdf.save(tmp_path / f'{name}.pdf')
    result = pe.compare_pdfs(tmp_path / 'a.pdf', tmp_path / 'b.pdf', lambda path, page: '')
    assert result['looks_alike'] and not result['equivalent']


def test_damaged_file_proves_nothing(tmp_path):
    (tmp_path / 'b.pdf').write_bytes(b'%PDF-1.4 broken')
    assert not pe.compare_pdfs(make(tmp_path / 'a.pdf'), tmp_path / 'b.pdf', no_ocr)['equivalent']


def test_dropped_not_and_changed_shall_are_seen():
    text = BODY.format(year='2023', rate='8.15')
    assert pe.compare_text(text, text) == []
    assert pe.compare_text(text, text.replace('shall not', 'shall'))
    assert pe.compare_text(text, text.replace('shall be', 'may be'))
    assert pe.compare_text(text, text.replace('paragraph 60', 'paragraph 68'))


def test_hindi_digits_count_as_the_same_number():
    assert pe.critical_tokens('दिनांक ०१.०४.२०२३') == pe.critical_tokens('दिनांक 01.04.2023') == ['01.04.2023']
