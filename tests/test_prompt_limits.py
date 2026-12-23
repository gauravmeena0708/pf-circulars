from types import SimpleNamespace

import pytest

from epfo.answer_generator import bounded_prompt, describe_llm_error, get_llm_answer
from epfo.policy_router import route_retrieval


def failure():
    error = RuntimeError('private provider response')
    error.response = SimpleNamespace(status_code=413)
    return error


def test_413_reports_request_limit_without_permission_advice():
    message = describe_llm_error(failure())
    assert 'limit (413)' in message
    assert 'Verify' not in message
    assert 'private' not in message


def test_budget_omits_whole_pages_and_preserves_original_citation_numbers():
    chunks = [
        {'text': 'a' * 16000, 'metadata': {}},
        {
            'text': 'Checked commencement page.',
            'metadata': {'evidence_status': 'curated relationship or commencement page'},
        },
    ]
    prompt = bounded_prompt('rules?', chunks, limit=9000, policy_context={'relationships': [], 'limitations': []})
    assert len(prompt) <= 9000
    assert 'Source [2]' in prompt
    assert 'Source [1]' not in prompt
    assert 'omitted' in prompt
    assert len(chunks[0]['text']) == 16000


def test_nonstream_413_retries_once_with_smaller_request():
    class Model:
        def __init__(self):
            self.calls = []

        def invoke(self, messages):
            self.calls.append(messages[0].content)
            if len(self.calls) == 1:
                raise failure()
            return SimpleNamespace(content='answer [1]')

    model = Model()
    chunks = [{'text': 'evidence ' * 1100, 'metadata': {}}]
    assert get_llm_answer('rules?', chunks, model) == 'answer [1]'
    assert len(model.calls) == 2
    assert len(model.calls[1]) < len(model.calls[0])


def test_stream_413_retries_before_output_and_never_duplicates_partial_answer():
    class Model:
        def __init__(self, partial=False):
            self.calls = 0
            self.partial = partial

        def stream(self, messages):
            self.calls += 1
            if self.calls == 1:
                if self.partial:
                    yield 'partial'
                raise failure()
            yield 'success'

    model = Model()
    assert list(get_llm_answer('rules?', [], model, stream=True)) == ['success']
    assert model.calls == 2
    partial = Model(True)
    out = list(get_llm_answer('rules?', [], partial, stream=True))
    assert out[0] == 'partial'
    assert partial.calls == 1


def test_unicode_request_obeys_byte_budget():
    chunks = [{'text': 'अध्याय ' * 1000, 'metadata': {}}]
    prompt = bounded_prompt('नियम क्या हैं?', chunks, answer_language='Hindi', limit=9000)
    assert len(prompt.encode('utf-8')) <= 9000


@pytest.mark.parametrize('detail', ['brief', 'detailed'])
def test_latest_jd_request_and_retry_retain_2025_evidence_before_old_sops(detail):
    from epfo.policy_router import route_retrieval

    question = 'What is the latest Joint Declaration policy and SOP version?'
    result = route_retrieval(question, '2026-10-28', lambda: [], mode='jd')
    for limit in (18000, 9000):
        prompt = bounded_prompt(
            question, result['chunks'], policy_context=result['policy_context'], limit=limit, answer_detail=detail
        )
        assert len(prompt.encode('utf-8')) <= limit
        numbered = prompt.split('POLICY EVIDENCE REVIEW')[0]
        assert '2025-08-13' in numbered
        assert '2025-01-16' in numbered
        assert 'In supersession of the directions' in numbered
        assert 'jd-2025-12-26' in prompt  # known missing original stays visible


def test_general_jd_procedure_retains_later_superseding_directions():
    from epfo.policy_router import route_retrieval

    question = 'What is the procedure for joint declaration profile update?'
    result = route_retrieval(question, '2026-10-28', lambda: [], mode='jd')
    for limit in (18000, 9000):
        prompt = bounded_prompt(question, result['chunks'], policy_context=result['policy_context'], limit=limit)
        numbered = prompt.split('POLICY EVIDENCE REVIEW')[0]
        assert '2025-01-16' in numbered
        assert 'In supersession of the directions' in numbered


@pytest.mark.parametrize('detail', ['brief', 'detailed'])
def test_origin_question_preserves_classification_and_original_citations_on_retry(detail):
    from epfo.policy_router import route_retrieval

    question = 'when was major and minor categories introduced in joint declaration member profile update process?'
    result = route_retrieval(question, '2026-12-18', lambda: [])
    chunks = result['chunks']
    sources = {
        (chunk['document_id'], chunk['metadata']['page_number']): (number, chunk['text'])
        for number, chunk in enumerate(chunks, 1)
    }
    for limit in (18000, 9000):
        prompt = bounded_prompt(
            question, chunks, policy_context=result['policy_context'], limit=limit, answer_detail=detail
        )
        assert len(prompt.encode('utf-8')) <= limit
        numbered = prompt.split('POLICY EVIDENCE REVIEW')[0]
        for key in [('jd-2021-02-12', 1), ('jd-2023-08-22', 6)]:
            number, text = sources[key]
            section = numbered.split(f'Source [{number}]', 1)[1].split('Source [', 1)[0]
            assert text in section
        assert 'Classification of changes:' in numbered
        if limit == 18000:
            assert 'In supersession of the directions' in numbered
    assert all('citation_number' not in c for c in chunks)


def test_closed_establishment_rule_from_an_old_manual_reaches_the_model():
    question = 'how to process pension claim if establishment is closed'
    result = route_retrieval(question, '2026-12-23', lambda: [])
    assert result['route'] == 'closed_establishments_policy'
    for limit in (18000, 9000):
        prompt = bounded_prompt(question, result['chunks'], policy_context=result['policy_context'], limit=limit)
        assert 'attested with\nofficial seal and date by the Magistrate or Gazetted Officer' in prompt
    # The 2021 rupee limits are for provident fund claims, not monthly pension.
    assert not any(c['document_id'].startswith('delegation') for c in result['chunks'])


def test_missing_returns_question_keeps_the_disbursement_steps():
    question = 'payment of PF when closed establishment did not submit Form 3A'
    result = route_retrieval(question, '2026-12-23', lambda: [])
    prompt = bounded_prompt(question, result['chunks'], policy_context=result['policy_context'])
    assert 'Regional Committee' in prompt and 'Public Notice' in prompt


def test_best_page_does_not_go_first_when_a_later_circular_changes_it():
    def page(doc, day, score):
        meta = dict(date=day, title=doc, circular_no=doc, page_number=1)
        return dict(document_id=doc, text=f'{doc} text ' * 300, score=score, metadata=meta)

    chunks = [page('old', '2001-01-01', 9.0), page('new', '2020-01-01', 1.0)]
    for kind, first in (('references', 'old'), ('supersedes', 'new')):
        relation = dict(source='new', target=first if kind == 'references' else 'old', type=kind)
        prompt = bounded_prompt('a question', chunks, policy_context={'relationships': [relation]})
        assert prompt.index(f'{first} text') < prompt.index(f'{"new" if first == "old" else "old"} text')


@pytest.mark.parametrize(
    "question,rule",
    [
        ("when does an account become inoperative", "55. Inoperative Account."),
        ("does the 2026 scheme change inoperative accounts", "55. Inoperative Account."),
        ("is interest paid on inoperative accounts", "(5) Interest shall not be credited"),
    ],
)
def test_2026_scheme_rule_on_inoperative_accounts_reaches_the_model(question, rule):
    result = route_retrieval(question, "2026-12-23", lambda: [])
    prompt = bounded_prompt(question, result["chunks"], policy_context=result["policy_context"])
    assert rule in prompt
