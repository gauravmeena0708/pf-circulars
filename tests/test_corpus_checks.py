from scripts.check_page_labels import judge, local_file
from scripts.classify_duplicates import kind

WORDS = ' '.join(f'word{chr(97 + i % 26)}{chr(97 + i // 26)}' for i in range(60))


def test_a_page_label_is_right_only_when_no_other_page_fits_better():
    text = 'the claim shall be settled within twenty days of receipt by the office'
    pages = {1: 'something else entirely about training and nominations', 2: 'Note: ' + text}
    assert judge(text, 2, pages) == 'right'
    assert judge(text, 1, pages) == 'wrong'
    assert judge(text, 1, {1: 'unreadable'}) == 'unclear'
    assert judge('too short', 1, pages) == 'too_short'


def test_a_file_name_used_in_two_folders_is_not_guessed():
    by_path = {'Circulars/Y1/A.pdf': 1, 'Circulars/Y2/A.pdf': 2}
    by_name = {'a.pdf': list(by_path)}
    assert local_file({'source_pdf_original_filename': 'A.pdf'}, by_path, by_name) is None
    link = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2/A.pdf'
    assert local_file({'source_pdf': link}, by_path, by_name) == 'Circulars/Y2/A.pdf'


def document(text, number='', date=''):
    return {'pages': {1: text}, 'number': number, 'date': date}


def test_one_changed_date_is_never_a_copy():
    a, b = f'{WORDS} rate for 2015-16', f'{WORDS} rate for 2016-17'
    assert kind(document(a), document(a))[0] == 'same_text'
    assert kind(document(a), document(b))[0] == 'differs_in_values'
    one, two = document(a, 'HRD/1/2', '01/02/2015'), document(b, 'HRD/1/2', '2015-02-01')
    assert kind(one, two)[0] == 'same_number_and_date'
