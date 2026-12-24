import pytest

from epfo.answer_length import choose_length


@pytest.mark.parametrize(
    'question',
    [
        'how to process pension claim if establishment is closed',
        'What is the procedure for a joint declaration profile update?',
        'What are the duties of a Recovery Officer under the Recovery Manual?',
        'Is EPFO statutory or autonomous? what is difference between the two?',
        'Is a transfer allowed? How do I apply?',
        'Explain para 68J',
        'पेंशन का दावा कैसे करें',
        'pension claim kaise kare',
    ],
)
def test_procedures_lists_and_comparisons_get_a_detailed_answer(question):
    assert choose_length(question) == 'detailed'


@pytest.mark.parametrize(
    'question',
    [
        'is interest paid on inoperative accounts',
        'What is the dearness relief rate for staff pensioners?',
        'Who revises the existing PPO for a PoHW case?',
        'How often can the briefcase reimbursement be claimed?',
        'Under what conditions is uploading the cheque leaf relaxed?',
        # Naming a procedure is not asking for one.
        'Under the 2023 joint declaration SOP, what governs matters that the SOP does not cover?',
        'when was major and minor categories introduced in joint declaration member profile update process?',
        'क्या निष्क्रिय खाते पर ब्याज मिलता है?',
        'inoperative accounts circulars',
    ],
)
def test_single_facts_and_unclear_questions_stay_brief(question):
    assert choose_length(question) == 'brief'


def test_what_the_reader_asks_for_comes_first():
    assert choose_length('Briefly, what is the procedure for a transfer claim?') == 'brief'
    assert choose_length('Is interest paid on inoperative accounts? Answer in detail') == 'detailed'
