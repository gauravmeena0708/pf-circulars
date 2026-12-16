"""The answer model is called through the Hugging Face router, without the Hub's provider list."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from epfo import answer_generator, config


@pytest.fixture
def router(monkeypatch):
    """A local stand-in for the router that records requests and streams one short answer."""
    seen = []
    monkeypatch.setenv('NO_PROXY', '127.0.0.1')  # a system proxy must not intercept the local server
    monkeypatch.setenv('no_proxy', '127.0.0.1')

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append({'path': self.path, 'auth': self.headers['Authorization'], **body})
            chunk = {
                'id': '1',
                'created': 0,
                'model': body['model'],
                'system_fingerprint': '',
                'choices': [
                    {'index': 0, 'delta': {'role': 'assistant', 'content': 'Hello [1]'}, 'finish_reason': None}
                ],
            }
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()
            self.wfile.write(f'data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n'.encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(answer_generator, 'HF_ROUTER_URL', f'http://127.0.0.1:{server.server_port}/v1')
    yield seen
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(
    'repo, provider, expected',
    [
        ('openai/gpt-oss-20b', 'groq', 'openai/gpt-oss-20b:groq'),
        ('openai/gpt-oss-20b:groq', 'auto', 'openai/gpt-oss-20b:groq'),
        ('openai/gpt-oss-20b:groq', 'groq', 'openai/gpt-oss-20b:groq'),
        ('openai/gpt-oss-20b', 'auto', 'openai/gpt-oss-20b'),
        ('openai/gpt-oss-20b', '', 'openai/gpt-oss-20b'),
    ],
)
def test_answers_stream_through_the_router(router, monkeypatch, repo, provider, expected):
    monkeypatch.setattr(config, 'LLM_REPO_ID', repo)
    monkeypatch.setattr(config, 'HF_INFERENCE_PROVIDER', provider)
    monkeypatch.setattr(config, 'LLM_REASONING_EFFORT', 'low')
    model = answer_generator.initialize_llm(hf_token='hf_test', max_new_tokens=50)
    parts = answer_generator.get_llm_answer('Question?', [{'text': 'Evidence', 'metadata': {}}], model, stream=True)
    assert ''.join(part if isinstance(part, str) else part.content for part in parts) == 'Hello [1]'
    (request,) = router
    assert request['path'] == '/v1/chat/completions'
    assert request['auth'] == 'Bearer hf_test'
    assert request['model'] == expected
    assert request['max_tokens'] == 50
    assert request['reasoning_effort'] == 'low'


def test_an_unsupported_provider_is_named_instead_of_blaming_the_token():
    text = answer_generator.describe_llm_error(ValueError('Model a/b is not supported by provider groq.'))
    assert 'is not served by provider' in text
    assert 'HF_TOKEN' not in text
    assert answer_generator.llm_error_kind(text) == 'model_not_served'
