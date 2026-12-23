"""Summarise saved usage events: common questions, weak spots and feedback.

    python -m scripts.usage_report --out <file outside the repo>      # private dataset (USAGE_DATASET, USAGE_DATASET_TOKEN)
    python -m scripts.usage_report --folder <folder of .jsonl files>  # a local copy

The report contains readers' questions: do not commit or publish it.
"""

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(folder):
    events = []
    for path in sorted(Path(folder).rglob('*.jsonl')):
        for line in path.read_text(encoding='utf-8').splitlines():
            if line.strip():
                events.append(json.loads(line))
    return sorted(events, key=lambda e: e['time'])


def _cell(text):
    return ' '.join(str(text or '').split()).replace('|', '\\|')


def _sources(event, limit=3):
    names = [f'{s.get("circular_no") or s.get("title")} ({s.get("date") or "no date"})' for s in event[:limit]]
    return '; '.join(names) or 'none'


def build(events, top=25):
    searches = [e for e in events if e['event'] == 'search']
    answers = [e for e in events if e['event'] == 'answer']
    feedback = [e for e in events if e['event'] == 'feedback']
    by_id = {e['search_id']: e for e in searches if e.get('search_id')}
    out = ['# Usage report', '']
    if not events:
        return '\n'.join([*out, 'No events saved yet.', ''])
    helpful = sum(e['helpful'] for e in feedback)
    out += [
        f'{events[0]["time"][:10]} to {events[-1]["time"][:10]}',
        '',
        f'- Searches: {len(searches)}',
        f'- Answers: {len(answers)} ({sum(e["outcome"] == "ok" for e in answers)} completed)',
        f'- Feedback: {helpful} helpful, {len(feedback) - helpful} not helpful',
        '',
        '## Marked not helpful',
        '',
        '| Question | Comment | First sources |',
        '|---|---|---|',
    ]
    for e in reversed([e for e in feedback if not e['helpful']]):
        found = by_id.get(e.get('search_id'), {}).get('source_list', [])
        out.append(f'| {_cell(e.get("question"))} | {_cell(e.get("comment"))} | {_cell(_sources(found))} |')

    def table(title, rows):
        counts = Counter(' '.join(e['question'].casefold().split()) for e in rows if e.get('question'))
        out.extend(['', f'## {title}', '', '| Times | Question |', '|---|---|'])
        out.extend(f'| {n} | {_cell(q)} |' for q, n in counts.most_common(top))

    table('Most common questions', searches)
    table('Questions with no checked topic (candidates for a new one)', [e for e in searches if not e.get('policy')])
    table('Questions with no source', [e for e in searches if not e.get('sources')])
    failed = {e.get('search_id') for e in answers if e['outcome'] != 'ok'}
    table('Questions whose answer failed', [e for e in searches if e.get('search_id') in failed])
    return '\n'.join([*out, ''])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--folder', type=Path, help='Read .jsonl files here instead of the private dataset')
    parser.add_argument('--out', type=Path, help='Write the report to this file instead of the screen')
    parser.add_argument('--top', type=int, default=25)
    args = parser.parse_args()
    if args.out and args.out.resolve().is_relative_to(ROOT):
        parser.error('Choose a file outside the repository: the report contains readers\' questions.')
    if args.folder:
        report = build(load(args.folder), args.top)
    else:
        from dotenv import load_dotenv
        from huggingface_hub import snapshot_download

        load_dotenv(ROOT / '.env')
        repo, token = os.environ.get('USAGE_DATASET'), os.environ.get('USAGE_DATASET_TOKEN')
        if not (repo and token):
            parser.error('Set USAGE_DATASET and USAGE_DATASET_TOKEN, or use --folder.')
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            snapshot_download(repo, repo_type='dataset', token=token, local_dir=folder, allow_patterns='events/**')
            report = build(load(folder), args.top)
    if args.out:
        args.out.write_text(report, encoding='utf-8')
    else:
        sys.stdout.reconfigure(encoding='utf-8')
        print(report)


if __name__ == '__main__':
    main()
