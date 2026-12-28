from datetime import date

import pytest

from scripts import audit_corpus as audit


@pytest.mark.parametrize(
    'value, problem',
    [
        ('', 'missing'),
        ('0000-00-00', 'missing'),
        ('31/02/2020', 'invalid'),
        ('01/01/2030', 'future'),
        ('2010-05-12', None),
    ],
)
def test_date_problem(value, problem):
    assert audit.date_problem(value, today=date(2026, 12, 28)) == problem


@pytest.mark.parametrize(
    'value, problem', [('-', 'missing'), ('No.BR/SRO/Sectt./', 'no_digit'), ('12', 'too_short'), ('WSU/2022/1', None)]
)
def test_number_problem(value, problem):
    assert audit.number_problem(value) == problem


def test_number_is_compared_without_the_listing_prefix_and_serial():
    assert audit.normal_number('HO No. HRD/4(9)2010/PQ/ 582') == audit.normal_number('No. HRD/4(9)2010/PQ/582')
    assert audit.number_stem('HO No. HRD/4(9)2010/PQ/ 582') == 'hrd492010pq'


def test_date_on_page_reads_usual_spellings_only():
    assert audit.date_on_page('2017-11-08', 'Dated: 8th November, 2017')
    assert audit.date_on_page('2017-11-08', 'Dated: 08.11.2017')
    assert not audit.date_on_page('2017-11-08', 'Dated: 18.11.2017')


def test_text_flags():
    long = 'The office shall send the return to the Head Office before the end of the month without fail. '
    assert audit.text_flags(long) == set()
    assert audit.text_flags('short') == {'short_page'}
    assert audit.text_flags(long + 'dated l0.04.2O15') == {'digit_letter_mix'}
    assert audit.text_flags(long + '\uf0b7') == {'private_use_glyphs'}


def test_near_copies_are_grouped_and_other_texts_are_not():
    base = ' '.join(f'word{i}' for i in range(300))
    signs = {
        1: audit.signature(base),
        2: audit.signature(base + ' end'),
        3: audit.signature(' '.join(f'x{i}' for i in range(300))),
    }
    assert audit.groups(audit.near_copies(signs)) == [[1, 2]]


def test_dates_that_cannot_exist_are_counted():
    from scripts.audit_corpus import impossible_dates

    assert impossible_dates('दिनांक: 26.05.207 और 17.12.2016') == (1, 2)
    assert impossible_dates('32/01/2015, 14-13-2015, 1.2.15') == (2, 3)
    assert impossible_dates('Rs. 47,600-1,51,100 and para 6.2') == (0, 0)
