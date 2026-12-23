"""Keep usage events in a private Hugging Face dataset, because the Space loses its log on restart.

On only inside a Space (SPACE_ID) with USAGE_DATASET and USAGE_DATASET_TOKEN set. Events wait in
memory and are committed in batches, one new file each, so a crash loses at most the last few minutes.
Nothing is sent unless the dataset is private. Files older than USAGE_RETENTION_DAYS are deleted, and
the dataset's history is squashed so that the deleted text does not stay in old commits.
"""

import logging
import os
import threading
from datetime import UTC, datetime, timedelta
from uuid import uuid4

LOG = logging.getLogger(__name__)
FLUSH_SECONDS = 300
MAX_WAITING = 5000
_queue_lock = threading.Lock()
_flush_lock = threading.Lock()
_waiting = []
_batch = None  # (path, lines) of a commit not yet confirmed; retried under the same name
_cleaned_on = None


def enabled():
    return all(os.environ.get(name, '').strip() for name in ('SPACE_ID', 'USAGE_DATASET', 'USAGE_DATASET_TOKEN'))


def retention_days():
    try:
        return max(1, int(os.environ.get('USAGE_RETENTION_DAYS', '180')))
    except ValueError:
        return 180


def add(line):
    if not enabled():
        return
    with _queue_lock:
        _waiting.append(line)
        del _waiting[:-MAX_WAITING]


def _api():
    from huggingface_hub import HfApi

    return HfApi(token=os.environ['USAGE_DATASET_TOKEN'].strip())


def flush(api=None, now=None):
    """Commit the waiting events and, once a day, remove old files. Returns whether all went well."""
    global _batch, _cleaned_on
    if not enabled():
        return True
    now = now or datetime.now(UTC)
    with _flush_lock:
        if _batch is None:
            with _queue_lock:
                if _waiting:
                    _batch = (f'events/{now:%Y-%m-%d}/{now:%H%M%S}-{uuid4().hex[:8]}.jsonl', _waiting[:])
                    _waiting.clear()
        if _batch is None and _cleaned_on == now.date():
            return True
        repo = os.environ['USAGE_DATASET'].strip()
        try:
            api = api or _api()
            if not api.dataset_info(repo).private:
                LOG.error('Usage events are not saved: the dataset is not private')
                return False
            if _batch is not None:
                path, lines = _batch
                api.upload_file(
                    path_or_fileobj=('\n'.join(lines) + '\n').encode('utf-8'),
                    path_in_repo=path,
                    repo_id=repo,
                    repo_type='dataset',
                    commit_message='Add usage events',
                )
                _batch = None
            if _cleaned_on != now.date():
                _delete_old(api, repo, now)
                _cleaned_on = now.date()
            return True
        except Exception as error:
            # The message could carry request details, so only its type is logged.
            LOG.warning('Usage events could not be saved yet (%s)', type(error).__name__)
            return False


def _delete_old(api, repo, now):
    from huggingface_hub import CommitOperationDelete

    oldest = f'{now - timedelta(days=retention_days()):%Y-%m-%d}'
    names = [n for n in api.list_repo_files(repo, repo_type='dataset') if n.startswith('events/')]
    old = [n for n in names if n.split('/')[1] < oldest]
    if old:
        api.create_commit(
            repo_id=repo,
            repo_type='dataset',
            operations=[CommitOperationDelete(path_in_repo=n) for n in old],
            commit_message='Delete old usage events',
        )
    # Squash daily rather than only after a deletion, so a squash that failed is always made good.
    api.super_squash_history(repo_id=repo, repo_type='dataset')
