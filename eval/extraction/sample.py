"""Choose the pilot pages: a seeded, stratified sample from the audit's page flags and the offline index.

    python -m eval.extraction.sample --audit-dir <dir with page_flags.csv> --out eval/extraction/sample.json

A document is taken once, for the first group that draws it, with page 1 and the page that shows the group's trait.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path

TABLE = re.compile(r'\b(?:s\.?|sl\.?|sr\.?)\s*no\b', re.I)
ANNEXURE = re.compile(r'^\W*annexure\b', re.I | re.M)
# Personal papers do not belong in a published sample.
PRIVATE = re.compile(
    r'rti|right to information|sr_?list|profile|seniority|transfer|posting|result|marks|pension.?case|legal.?heir', re.I
)
PER_GROUP = 7


def groups_of(doc, pages, text):
    """{group: page that shows it} for one document. ``pages`` are the rows of page_flags.csv."""
    found = {}
    year = (doc['cir_date'] or '')[:4]
    confident = [float(p['confidence']) for p in pages if p['confidence']]
    methods = {p['method'] for p in pages}
    if doc['total_pages'] >= 40:
        found['long_manual'] = pages[len(pages) // 2]['page']
    for p in pages:
        if p['method'] == 'text' and re.search('many_unknown|private_use|control', p['flags']):
            found.setdefault('broken_text_layer', p['page'])
        if p['method'] != 'text' and 'digit_letter' in p['flags']:
            found.setdefault('known_ocr_errors', p['page'])
        body = text(p['page'])
        if len(TABLE.findall(body)) == 1 and len(re.findall(r'^\W*\d{1,3}\W', body, re.M)) >= 5:
            found.setdefault('table', p['page'])
        if p['page'] > 1 and ANNEXURE.search(body[:200]):
            found.setdefault('annexure', p['page'])
    if confident and sum(confident) / len(confident) < 65:
        found['poor_scan'] = min((p for p in pages if p['confidence']), key=lambda p: float(p['confidence']))['page']
    if doc['lang'] == 'hi':
        found['hindi_or_bilingual'] = pages[0]['page']
    if methods == {'ocr_eng'} and '2005' < year < '2013':
        found['old_scan'] = pages[0]['page']
    if methods == {'text'} and year >= '2022':
        found['recent_digital'] = pages[0]['page']
    return found


def choose(candidates, per_group, seed):
    """[(group, document id)]; scarce groups draw first so that common ones cannot use up their documents."""
    rng = random.Random(seed)
    taken, chosen = set(), []
    for group in sorted(candidates, key=lambda g: (len(candidates[g]), g)):
        ids = sorted(set(candidates[group]) - taken)
        for doc in rng.sample(ids, min(per_group, len(ids))):
            taken.add(doc)
            chosen.append((group, doc))
    return chosen


def main(argv=None):
    from dotenv import load_dotenv

    from scripts.audit_corpus import INDEX, read_only

    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--audit-dir', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--per-group', type=int, default=PER_GROUP)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--mirror', default=os.environ.get('OFFLINE_INDEX_ROOT'))
    args = parser.parse_args(argv)
    mirror = Path(args.mirror.strip('\'"'))
    root = Path(__file__).resolve().parents[2]
    links = json.loads((root / 'epfo/pdf_links.json').read_bytes())['links']
    db = read_only(mirror / INDEX)
    names = 'id rel_path lang total_pages cir_date subject ref_no'.split()
    docs = {r[0]: dict(zip(names, r)) for r in db.execute(f'select {", ".join(names)} from documents')}
    flags = defaultdict(list)
    with (args.audit_dir / 'page_flags.csv').open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            row['page'] = int(row['page'])
            flags[int(row['doc_id'])].append(row)
    texts = {(int(d), int(p)): t for d, p, t in db.execute('select c2, c3, c0 from pages_content') if int(d) in flags}
    candidates, trait = defaultdict(list), {}
    for doc_id, pages in flags.items():
        doc = docs[doc_id]
        if PRIVATE.search(doc['rel_path'] + ' ' + (doc['subject'] or '')):
            continue
        found = groups_of(doc, pages, lambda page, d=doc_id: texts.get((d, page), ''))
        path = doc['rel_path'].removeprefix('Circulars/')
        if doc['subject'] and path != doc['rel_path'] and path not in links and doc['total_pages'] <= 5:
            found['no_current_official_url'] = 1
        for group, page in found.items():
            candidates[group].append(doc_id)
            trait[group, doc_id] = page
    sample = []
    for group, doc_id in choose(candidates, args.per_group, args.seed):
        doc = docs[doc_id]
        sample.append(
            {
                'group': group,
                'doc_id': doc_id,
                'path': doc['rel_path'],
                'sha256': hashlib.sha256((mirror / doc['rel_path']).read_bytes()).hexdigest(),
                'lang': doc['lang'],
                'date': doc['cir_date'],
                'circular_no': doc['ref_no'],
                'total_pages': doc['total_pages'],
                'pages': sorted({1, trait[group, doc_id]}),
            }
        )
    manifest = {
        'seed': args.seed,
        'per_group': args.per_group,
        'candidates': {g: len(v) for g, v in sorted(candidates.items())},
        'documents': sample,
    }
    args.out.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n')
    print(manifest['candidates'], len(sample), 'documents', sum(len(d['pages']) for d in sample), 'pages')


if __name__ == '__main__':
    main()
