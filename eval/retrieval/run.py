"""Run API-equivalent local retrieval only. No generation or hosted calls."""

import argparse
import json
import os
import time
from pathlib import Path

BASE = Path(__file__).parent


def retrieve(case):
    from epfo import config, currency
    from epfo.policy_router import route_retrieval
    from web_api.app import circular_index, hybrid_search

    query = case["question"]
    result = route_retrieval(
        query,
        case["as_of"],
        lambda: hybrid_search(query, extra=currency.EXTRA_CANDIDATES)[: config.TOP_N_RETRIEVAL],
        named_search=lambda cutoff: circular_index().find(query, cutoff),
    )
    hits = []
    for c in result["chunks"][:5]:
        m = c['metadata']
        hits.append(
            dict(
                doc=c.get('document_id') or m.get('policy_document_id'),
                url=m.get('source_url') or m.get('english_pdf_link'),
                file=m.get('source_pdf_original_filename'),
                page=m.get('page_number') if m.get('page_provenance') == 'physical_pdf_page' else None,
                title=m.get('title'),
            )
        )
    return dict(id=case['id'], question=query, as_of=case['as_of'], route=result['route'], hits=hits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--subset', choices=['policy', 'citations', 'all'], default='all')
    args = parser.parse_args()
    import logging

    logging.basicConfig(level=logging.WARNING)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    cases = json.loads((BASE / 'questions.json').read_bytes())
    if args.subset != 'all':
        cases = [
            c
            for c in cases
            if c['id'].startswith(('statute/', 'hindi/', 'legacy/', 'unsupported/')) == (args.subset == 'citations')
        ]
    seen = set()
    if args.resume and args.output.exists():
        seen = {json.loads(line)['id'] for line in args.output.read_text('utf8').splitlines()}
    start = time.monotonic()
    with args.output.open('a' if args.resume else 'x', encoding='utf8') as f:
        for i, case in enumerate(cases, 1):
            if case['id'] in seen:
                continue
            result = retrieve(case)
            f.write(json.dumps(result, ensure_ascii=False) + '\n')
            f.flush()
            if i % 20 == 0 or i == len(cases):
                print(i, round(time.monotonic() - start, 1), flush=True)


if __name__ == '__main__':
    main()
