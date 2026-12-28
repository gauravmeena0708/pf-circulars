"""Sort the audit's identical and near-identical circulars into kinds. Reads only; nothing is merged or deleted.

    python -m scripts.classify_duplicates --audit-dir processed_pdf_data/corpus_audit --out <file.json>

Kinds, from strongest to weakest:
    byte_identical          same SHA-256 (from the audit's hashes)
    same_text               different bytes; every date, number and operative word agrees and 98% of the words
    same_number_and_date    texts differ, but the issuer gave both one number and one date: another scan, a corrected
                            copy or a translation; a person must look
    differs_in_values       nearly the same words, but dates, numbers or operative words differ: a revision, a
                            yearly repeat or OCR noise. Never treat these as copies.
    text_differs            alike only in part
Which circular replaces which is not decided here: only a circular's own words show that (policy_data/README.md).
"""

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_corpus import normal_number, parse_date, read_only
from scripts.pdf_equivalence import compare_text


def kind(first, second):
    """Kind of a near-identical pair. Each is {'pages': {number: text}, 'number': str, 'date': str}."""
    a, b = first['pages'], second['pages']
    reasons = []
    if a.keys() == b.keys():
        reasons = [r for n in a for r in compare_text(a[n], b[n])]
        if a and not reasons:
            return 'same_text', []
    else:
        reasons = [f'{len(a)} and {len(b)} pages with text']
    number, date = normal_number(first['number']), parse_date(first['date'])
    if number and date and number == normal_number(second['number']) and date == parse_date(second['date']):
        return 'same_number_and_date', reasons[:3]
    if any(r.startswith('numbers or operative') for r in reasons):
        return 'differs_in_values', reasons[:3]
    return 'text_differs', reasons[:3]


def main(argv=None):
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--audit-dir', type=Path, required=True, help='folder with hashes.json and pages.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mirror', default=os.environ.get('OFFLINE_INDEX_ROOT'))
    args = parser.parse_args(argv)
    identical = json.loads((args.audit_dir / 'hashes.json').read_bytes())['groups']
    pairs = json.loads((args.audit_dir / 'pages.json').read_bytes())['near_copies']
    representative = {path: group[0] for group in identical for path in group}
    db = read_only(Path(args.mirror.strip('\'"')) / '_offline_index/circulars.sqlite')
    wanted = {p for a, b, _ in pairs for p in (a, b)}
    documents = {
        i: {'path': p, 'number': n or '', 'date': d or '', 'pages': {}}
        for i, p, n, d in db.execute('select id, rel_path, ref_no, cir_date from documents')
        if p in wanted
    }
    for i, page, body in db.execute('select cast(c2 as integer), cast(c3 as integer), c0 from pages_content'):
        if i in documents:
            documents[i]['pages'][page] = body
    by_path = {d['path']: d for d in documents.values()}
    rows, seen = [], set()
    for a, b, score in pairs:
        x, y = sorted((representative.get(a, a), representative.get(b, b)))
        if x == y or (x, y) in seen:  # copies of one file: already counted as byte_identical
            continue
        seen.add((x, y))
        name, reasons = kind(by_path[a], by_path[b])
        rows.append({'kind': name, 'first': a, 'second': b, 'similarity': round(score, 3), 'reasons': reasons})
    summary = {
        'byte_identical': {'groups': len(identical), 'files': sum(map(len, identical))},
        'other_pairs': dict(Counter(r['kind'] for r in rows)),
        'pairs': rows,
    }
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'pairs'}, indent=1))
    for name in summary['other_pairs']:
        for r in [r for r in rows if r['kind'] == name][:3]:
            print(name, r['first'], '|', r['second'], r['reasons'][:1])


if __name__ == '__main__':
    main()
