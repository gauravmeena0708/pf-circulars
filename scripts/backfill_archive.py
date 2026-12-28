"""Build a separate GitHub Pages supplement from the local mirror, without altering OCR or search data.

python -m scripts.backfill_archive --output processed_pdf_data/extra-pages.json
"""

import argparse
import hashlib
import json
import os
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from pathlib import Path
from urllib.parse import unquote, urlsplit

from dotenv import load_dotenv

from scripts.add_missing_pages import COPY_LIST, MIN_OCR_CONFIDENCE, RTI, is_prose, reread_pages, sequences, words
from scripts.build_archive import ROOT, archive_texts, circular_dedupe_key, year_for
from scripts.index_hindi_circulars import CONTACT

PRIVATE = re.compile(
    r'\b(?:gmail|yahoo|hotmail|rediffmail|outlook)\b|\b\d{5}\s+\d{5}\b|\b[6-9]\d{2}[-. ]\d{3}[-. ]\d{4}\b|'
    r'\b(?:father|husband)\s*[:.-]|\b(?:patient|dependent)\b.*\b(?:diagnosis|hospitalized|treatment)\b|'
    r'@|\b[A-Z]{5}\d{4}[A-Z]\b|(?<!\d)(?:\d[ \t-]?){9,}\d(?!\d)|'
    r'\b(?:residential address|date of birth|father.s name|roll no|personal details|mobile no|home address|'
    r'd\.?o\.?b|roll number|candidate name|name of (?:the )?(?:officer|employee|participant|trainee))\b|'
    r'\b(?:phone|mobile|fax|tel|contact|aadh?aar|uan|pan|ppo|bank account|member id|pf account|pf no)'
    r'[ \t./:-]*(?:no|number)?[ \t:.\-+]*\d|(?<!\d)\d{4}\s+\d{4}\s+\d{4}(?!\d)',
    re.I,
)
HONORIFIC = re.compile(r'\b(?:Smt|Shri|Sh|Mr|Ms|Dr)\.?\s+', re.I)
LIST = re.compile(
    r'list of candidates|rank list|merit list|provisional list|name of candidate|marks secured|'
    r'roster|seniority|nomination list|selected candidates|list of (?:officers|officials|participants|employees|trainees)'
    r'|exam.{0,24}result|result.{0,24}exam|marks obtained|staff list|attendance sheet|gradation list|SSA_Result',
    re.I,
)


def reason(text, method, confidence):
    if not text.strip():
        return 'no_text'
    if (
        RTI.search(text)
        or CONTACT.search(text)
        or PRIVATE.search(text)
        or LIST.search(text)
        or len(HONORIFIC.findall(text)) >= 4
    ):
        return 'privacy'
    if COPY_LIST.search(text):
        return 'distribution_list'
    if method == 'ocr_hin_eng' or (method != 'text' and (confidence is None or confidence < MIN_OCR_CONFIDENCE)):
        return 'poor_scan'
    if len(words(text)) < 12 or not is_prose(text) or '\ufffd' in text or re.search('[\ue000-\uf8ff]', text):
        return 'review'
    return None


def candidates(records, texts):
    """Match by complete retired-site path. A # suffix sometimes lists other attachments."""
    seen = set()
    for row in sorted(records, key=lambda r: year_for(r) == 'Unknown'):
        identity = circular_dedupe_key(row)
        if identity in seen:
            continue
        seen.add(identity)
        for key in ('english_pdf_link', 'hindi_pdf_link'):
            url = row.get(key)
            record = texts.get(url)
            if not record or record.get('pages') or not record.get('ocr_content', '').strip():
                continue
            start, total = (int(record.get(k) or 0) for k in ('pages_indexed', 'total_pages'))
            if not 0 < start < total:
                continue
            parsed = urlsplit(url)
            if parsed.hostname != 'www.epfindia.gov.in' or not parsed.path.startswith('/site_docs/PDFs/Circulars/'):
                continue
            path = unquote(parsed.path.removeprefix('/site_docs/PDFs/')).casefold()
            yield path, (url, row.get('title') or '', start, total)
            break


def collect(root, db, records, texts, rereads):
    targets = dict(candidates(records, texts))
    stats = Counter(documents=len(targets), missing_pages=sum(t - s for _, _, s, t in targets.values()))
    holds = Counter()
    docs = {}
    for doc, path, total, size, mtime in db.execute('select id, rel_path, total_pages, size, mtime from documents'):
        target = targets.pop(path.casefold(), None)
        if not target:
            continue
        url, title, start, expected = target
        source = root / path
        label = f'{path} {title}'
        if RTI.search(label) or LIST.search(label) or RTI.search(texts[url]['ocr_content']):
            holds['privacy'] += expected - start
            continue
        if (
            total != expected
            or not source.is_file()
            or (size, mtime) != (source.stat().st_size, source.stat().st_mtime)
        ):
            holds['source_changed'] += expected - start
            continue
        docs[doc] = (path.casefold(), url, start, total)
    holds['no_match'] = sum(t - s for _, _, s, t in targets.values())
    pages = defaultdict(dict)
    for doc, n, body, method, conf in db.execute('select doc_id, page_no, body, method, conf from pages'):
        if int(doc) in docs:
            pages[int(doc)][int(n)] = (body or '', method, conf)
    output = {}
    for doc, (path, url, start, total) in docs.items():
        base = texts[url]['ocr_content']
        opening = [pages[doc].get(n, ('',))[0] for n in range(1, start + 1)]
        # A five-page offline export must still be from the same edition. Older two-page
        # exports have different OCR; retain those verbatim without inferring boundaries.
        if ''.join(base.split()) != ''.join(''.join(opening).split()):
            earlier = sequences(base)
            shared = earlier & sequences(' '.join(opening))
            if texts[url].get('source') == 'offline_index' or len(shared) < max(30, 0.35 * len(earlier)):
                holds['opening_changed'] += total - start
                continue
        extra = {}
        for n in range(start + 1, total + 1):
            text, method, conf = pages[doc].get(n, ('', 'text', None))
            retry = rereads.get((path, n))
            if retry and (method == 'ocr_hin_eng' or (conf is not None and conf < MIN_OCR_CONFIDENCE)):
                if len(words(retry)) >= 0.8 * len(words(text)):
                    text, method, conf = retry, 'reread', MIN_OCR_CONFIDENCE
            skip = reason(text, method, conf)
            if skip:
                holds[skip] += 1
                continue
            extra[n] = text.strip()
            stats[method] += 1
        if extra:
            item = dict(
                start=start, total=total, original_sha256=hashlib.sha256(base.encode()).hexdigest(), pages=extra
            )
            if '\n\n'.join(opening) == base:
                item['lengths'] = list(map(len, opening))
            output[url] = item
            stats['pages_added'] += len(extra)
            stats['extended'] += 1
            stats['completed'] += start + len(extra) == total
    assert stats['pages_added'] + sum(holds.values()) == stats['missing_pages']
    return output, dict(stats=stats, held_pages=holds)


def main():
    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--root', type=Path, default=os.getenv('OFFLINE_INDEX_ROOT'))
    args = parser.parse_args()
    if not args.root:
        parser.error('set OFFLINE_INDEX_ROOT or pass --root')
    index = args.root / '_offline_index'
    rereads = {}
    for name in ('poor_scans.sqlite', 'hindi_scans.sqlite'):
        path = index / 'reread' / name
        if path.is_file():
            rereads.update(reread_pages(path))
    records = json.loads((ROOT / 'circular-data.json').read_bytes())
    with closing(sqlite3.connect((index / 'circulars.sqlite').resolve().as_uri() + '?mode=ro', uri=True)) as db:
        output, report = collect(args.root, db, records, archive_texts(), rereads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=1, ensure_ascii=False, sort_keys=True) + '\n', encoding='utf8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
