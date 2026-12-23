"""Saved usage events go only to a private dataset, survive a failed upload and are really deleted."""

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import web_api.app as module
from epfo import usage, usage_store
from scripts import usage_report

NOW = datetime(2026, 12, 24, 10, 0, tzinfo=UTC)


class FakeHub:
    def __init__(self, private=True, files=(), failures=0):
        self.private, self.files, self.failures = private, {name: b'' for name in files}, failures
        self.squashed = 0

    def dataset_info(self, repo):
        return SimpleNamespace(private=self.private)

    def upload_file(self, *, path_or_fileobj, path_in_repo, **kwargs):
        self.files[path_in_repo] = path_or_fileobj
        if self.failures:
            self.failures -= 1
            raise ConnectionError('the reply was lost')

    def list_repo_files(self, repo, repo_type):
        return list(self.files)

    def create_commit(self, *, operations, **kwargs):
        for operation in operations:
            del self.files[operation.path_in_repo]

    def super_squash_history(self, **kwargs):
        self.squashed += 1

    def events(self):
        return [json.loads(line) for data in self.files.values() for line in data.decode().splitlines()]


@pytest.fixture
def store(monkeypatch):
    for name, value in {'SPACE_ID': 'a/b', 'USAGE_DATASET': 'a/usage', 'USAGE_DATASET_TOKEN': 'test-only'}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv('USAGE_LOG_FILE', raising=False)
    monkeypatch.setattr(usage_store, '_waiting', [])
    monkeypatch.setattr(usage_store, '_batch', None)
    monkeypatch.setattr(usage_store, '_cleaned_on', None)
    return usage_store


@pytest.mark.parametrize('missing', ['SPACE_ID', 'USAGE_DATASET', 'USAGE_DATASET_TOKEN'])
def test_nothing_is_kept_until_it_is_switched_on(store, monkeypatch, missing):
    monkeypatch.delenv(missing)
    usage.record('feedback', helpful=True, question='x')
    assert store._waiting == [] and store.flush(FakeHub(), NOW)


def test_nothing_is_sent_to_a_public_dataset(store):
    hub = FakeHub(private=False)
    usage.record('feedback', helpful=True, question='x')
    assert store.flush(hub, NOW) is False and hub.files == {}


def test_a_failed_upload_is_retried_without_loss_or_duplicates(store):
    hub = FakeHub(failures=1)
    usage.record('feedback', helpful=True, question='first')
    assert store.flush(hub, NOW) is False
    usage.record('feedback', helpful=True, question='second')
    assert store.flush(hub, NOW) and store.flush(hub, NOW)
    assert [e['question'] for e in hub.events()] == ['first', 'second']


def test_old_events_are_deleted_from_the_history_too(store):
    hub = FakeHub(files=['README.md', 'events/2026-06-26/a.jsonl', 'events/2026-06-27/b.jsonl'])
    assert store.flush(hub, NOW)
    assert list(hub.files) == ['README.md', 'events/2026-06-27/b.jsonl'] and hub.squashed == 1


def test_search_and_feedback_reach_the_store_and_the_report(store, tmp_path):
    client = TestClient(module.app, headers={'X-Workspace-Session': 'c' * 32})
    question = 'Bank KYC employer approval for UAN 1001 2345 6789?'
    body = {'question': question, 'policy': 'bank_kyc', 'as_of': '2025-04-03'}
    packet = client.post('/api/search', json=body).json()
    client.post(
        '/api/feedback', json={'packet_id': packet['packet_id'], 'helpful': False, 'comment': 'Call 9876543210'}
    )
    hub = FakeHub()
    assert store.flush(hub, NOW)
    search, feedback = hub.events()
    assert search['question'] == 'Bank KYC employer approval for UAN [number]?'
    assert len(search['source_list']) == search['sources'] and search['source_list'][0]['circular_no']
    assert feedback['search_id'] == search['search_id'] and feedback['comment'] == 'Call [number]'
    assert 'c' * 32 not in json.dumps([search, feedback])

    (tmp_path / 'events.jsonl').write_bytes(next(iter(hub.files.values())))
    report = usage_report.build(usage_report.load(tmp_path))
    assert '0 helpful, 1 not helpful' in report and search['source_list'][0]['circular_no'] in report


@pytest.mark.parametrize(
    'typed, saved',
    [
        ('UAN 100123456789 not linked', 'UAN [number] not linked'),
        ('Aadhaar 1234-5678-9012', 'Aadhaar [number]'),
        ('call +91 98765 43210', 'call +[number]'),
        ('यूएएन १००१२३४५६७८९', 'यूएएन [number]'),
        ('member DL/CPM/0012345/000/0000123', 'member [member id]'),
        ('member DLCPM00123450000000123', 'member DLCPM[number]'),
        ('PAN ABCDE1234F, mail a.b@example.com', 'PAN [PAN], mail [email]'),
        # Dates, circular numbers and amounts are what the questions are about.
        ('from 2024-08-02 2025-01-16', 'from 2024-08-02 2025-01-16'),
        ('WSU/2023/12/InoperativeAccountsinEPF/3978 dated 02-08-2024', None),
        ('WSU/ErroneousLinkingofUAN/E-838432/2024-25/10', None),
        ('G.S.R. 525(E), limit 15000 or 1,50,000', None),
    ],
)
def test_personal_numbers_are_masked_but_circular_numbers_are_not(typed, saved):
    assert usage.mask(typed) == (saved or typed)
