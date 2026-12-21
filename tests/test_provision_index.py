import pytest

from scripts import build_provision_index as tool


def cites(text):
    return [(instrument, number, clause, inferred) for instrument, number, clause, inferred, *_ in tool.citations(text)]


@pytest.mark.parametrize(
    'text,expected',
    [
        ('advance under Para 68L(3) of the EPF Scheme, 1952', [('epf_scheme', '68L', '(3)', False)]),
        ('in terms of para 12 of the Employees’ Pension Scheme, 1995', [('eps', '12', '', False)]),
        ('para 22 of the EDLI Scheme, 1976', [('edli', '22', '', False)]),
        ('assessment under section 7A of the EPF & MP Act, 1952', [('epf_act', '7A', '', False)]),
        ('damages U/S 14 -B of the Act as on 31.01.2021', [('epf_act', '14B', '', True)]),
        ('Section 142 of the Code on Social Security, 2020 has come into force', [('code_ss', '142', '', False)]),
        ('an appeal under section 7-I of the Repealed Act', [('epf_act', '7I', '', False)]),
    ],
)
def test_named_and_unmistakable_citations_are_found(text, expected):
    assert cites(text) == expected


@pytest.mark.parametrize(
    'text',
    [
        'as stated in para 4 above, the officers shall report',  # the circular's own paragraph
        'pay fixation as per para 4 of the MACP Scheme, 2009',  # another scheme
        'the CPIO under Section 5(1) of the said Act shall reply within 30 days',  # the RTI Act
        'penalty under Section 78 of the Act and Section 77',  # no such EPF Act section
        'an offence under section 406 of the Indian Penal Code',
        'liable for penalties under Section 20 of the said Act',
    ],
)
def test_other_paragraphs_and_laws_are_left_out(text):
    assert cites(text) == []


def test_every_number_in_a_list_is_cited():
    found = cites('withdrawals under paras 68H, 68J, 68K and 68L of the E. P. F. Schemes, 1952')
    assert [n for _, n, _, _ in found] == ['68H', '68J', '68K', '68L']
    assert {i for i, *_ in found} == {'epf_scheme'}


def test_a_generic_scheme_is_inferred_from_the_passage():
    text = 'Under the Employees’ Pension Scheme, 1995 members may opt. In terms of para 12 of the Scheme the pension'
    assert ('eps', '12', '', True) in cites(text)


def test_the_snippet_marks_the_citation():
    text = 'x' * 300 + ' under para 68L of the EPF Scheme, 1952 ' + 'y' * 300
    start = text.index('para')
    before, cited, after = tool.snippet(text, start, start + len('para 68L'))
    assert cited == 'para 68L' and before.startswith('…') and after.endswith('…')


def test_a_subdivision_number_is_not_a_provision():
    assert [n for _, n, _, _ in cites('conferred by sub-para 3 of para 24 of the EPF Scheme, 1952')] == ['24']
    assert [n for _, n, _, _ in cites('sub-section 2 of section 7 of the EPF & MP Act, 1952')] == ['7']
