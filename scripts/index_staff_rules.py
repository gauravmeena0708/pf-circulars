"""Add EPFO's recruitment rules and staff service regulations to the index.

    python scripts/index_staff_rules.py --pdf-dir <folder> --report-only
    python scripts/index_staff_rules.py --pdf-dir <folder> --output-dir <folder outside the repo>

The issuer's Manuals and Guidelines page publishes the notified recruitment rules of each cadre
and the staff regulations (conditions of service, conduct and appeal, seniority, residences,
delegation of powers). The search index held only circulars about them. The documents are read
from the addresses in docs/epfo-inventory/sources.csv; a PDF already in --pdf-dir is used as it is.

Many are Gazette copies, scanned or printed in Hindi and English, so every page is also read with
Tesseract, which replaces the PDF's own text where it reads clearly better (as for the old
notifications).
Passages carry the physical page number and the file's SHA-256. The documents carry no reliable
date in their name, so passages are undated; the notification date is in the text. Blank APAR
forms and the general procurement manuals are left out. Documents already indexed are skipped.
Copy the three staged files over vector_store/data_index/ only after reading the report.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.add_missing_pages import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_DIGIT_SHARE,
    MIN_WORDS,
    build,
    is_prose,
    words,
)
from scripts.index_old_notifications import choose, page_readings  # noqa: E402

INVENTORY = ROOT / 'docs/epfo-inventory/sources.csv'
RULES = re.compile(r'/(?:RR_|Amend_RR|Amnd_RR|PPS_RR|Amended_2018)[^/]*\.pdf$', re.I)
# Staff regulations on the same page. The inventory's titles for the last two are shifted by one
# row (they carry the title of the entry above), so these titles are taken from the documents.
REGULATIONS = {
    'EPF_StaffServiceRegulations1962_AmdUptoAugust1992.pdf': (
        'EPF Staff (Conditions of Service) Regulations, 1962, as amended up to August 1992'
    ),
    'EPF_StaffServiceRegulations2008.pdf': (
        "Employees' Provident Fund (Officers and Employees' Conditions of Service) Regulations, 2008"
    ),
    'EPF_StaffServiceRegulations2025.pdf': (
        "Employees' Provident Fund (Officers and Employees' Conditions of Service) Regulations, 2025"
    ),
    'EPF_SeniorityFixationRegulations1989.pdf': "Employees' Provident Fund Staff (Fixation of Seniority) Regulations, 1989",
    'EPF_CCARules.pdf': 'EPF Staff (Classification, Control and Appeal) Rules, 1971',
    'Quarter_Allotment_Rules_English.pdf': (
        "Employees' Provident Fund Central Board Employees (Allotment of Residences) Rules"
    ),
    'Delegation_AdmnFinPowers-1-1.pdf': 'EPFO schedule of administrative and financial powers',
}
# Titles taken from the documents where the page's label is wrong. One file amends the rules of four
# Information Systems posts; both OL files are the Director (Official Language) Amendment Rules, 2017,
# although the page labels one of them Deputy Director.
POSTS = {
    'Amended_2018.pdf': 'Director, Joint Director, Deputy Director and Assistant Director (IS) Amendment (2018)',
    'RR_DD_OL.pdf': 'Director (Official Language) Amendment (2017)',
    'RR_DIR_OL.pdf': 'Director (Official Language) Amendment (2017)',
}


def local_name(url):
    """The file name the offline library uses: brackets in the web name become underscores."""
    return unquote(url.rsplit('/', 1)[-1]).replace('(', '_').replace(')', '')


def sources(inventory=INVENTORY):
    """[{url, file, title}] for the recruitment rules and regulations on the issuer's manuals page."""
    found, seen = [], set()
    with open(inventory, encoding='utf-8-sig') as handle:
        for row in csv.DictReader(handle):
            url = row['Source'].strip()
            if row['Collection'] != 'Manuals and rules' or url in seen:
                continue
            name = unquote(url.rsplit('/', 1)[-1])
            if name in REGULATIONS:
                title = REGULATIONS[name]
            elif RULES.search(url):
                post = POSTS.get(name, ' '.join(row['Record'].split()))
                title = f'EPFO Recruitment Rules: {post}'
            else:
                continue
            seen.add(url)
            found.append({'url': url, 'file': local_name(url), 'title': title})
    return found


def fetch(source, pdf_dir):
    """Path of the PDF, downloaded into pdf_dir when it is not there; None when the address fails."""
    path = Path(pdf_dir) / source['file']
    if path.exists():
        return path
    import requests

    response = requests.get(source['url'], timeout=180, headers={'User-Agent': 'Mozilla/5.0'})
    if response.status_code != 200 or not response.content.startswith(b'%PDF-'):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def passages(source, path, pages, held_keys):
    """[(text, metadata)] for one document, and the counts behind them."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    counts, added = Counter(), []
    for page, text, method in pages:
        counts[f'pages_{method}'] += 1
        for chunk in splitter.split_text(text or ''):
            if len(words(chunk)) < MIN_WORDS:
                counts['chunks_too_short'] += 1
                continue
            letters = sum(c.isalpha() for c in chunk)
            digits = sum(c.isdigit() for c in chunk)
            if digits > MAX_DIGIT_SHARE * (letters + digits):
                counts['chunks_skipped_figures'] += 1
                continue
            if not is_prose(chunk):
                counts['chunks_skipped_unreadable'] += 1
                continue
            key = hash(tuple(words(chunk)))
            if key in held_keys:
                counts['chunks_skipped_repeated'] += 1
                continue
            held_keys.add(key)
            added.append(
                (
                    f'{source["title"]}\n{chunk}',
                    {
                        'source_pdf': source['url'],
                        'source_pdf_original_filename': unquote(source['url'].rsplit('/', 1)[-1]),
                        'page_number': page,
                        'page_provenance': 'physical_pdf_page',
                        'total_pages': len(pages),
                        'serial_no': 'STAFF_RULES',
                        'title': source['title'],
                        'circular_no': '',
                        'date': '',
                        'english_pdf_link': source['url'],
                        'source_url': source['url'],
                        'hindi_pdf_link': None,
                        'doc_type': 'staff_rules',
                        'extraction_method': method,
                        'sha256': digest,
                        'added_by': 'staff_rules',
                    },
                )
            )
    counts['passages'] = len(added)
    return added, counts


def indexed_links(passages_db):
    with sqlite3.connect(f'file:{Path(passages_db).as_posix()}?mode=ro', uri=True) as db:
        rows = db.execute("select distinct json_extract(metadata, '$.english_pdf_link') from passages")
        return {row[0] for row in rows}


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pdf-dir', type=Path, required=True, help='Folder holding (or to receive) the PDFs')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) // 2), help='Tesseract runs')
    parser.add_argument('--page-cache', type=Path, help='JSON file keeping both readings of each page between runs')
    parser.add_argument('--report-only', action='store_true', help='Read the documents, count passages and stop')
    args = parser.parse_args()
    if not args.report_only and not args.output_dir:
        parser.error('--output-dir is required unless --report-only is given')
    held = indexed_links(args.index_dir / 'faiss_index.passages.db')
    cache = (
        json.loads(args.page_cache.read_text(encoding='utf-8')) if args.page_cache and args.page_cache.exists() else {}
    )
    report, added, keys, missing = Counter(), [], set(), []
    for source in sources():
        if source['url'] in held:
            report['already_indexed'] += 1
            continue
        path = fetch(source, args.pdf_dir)
        if path is None:
            missing.append(source['url'])
            continue
        if source['file'] not in cache:
            cache[source['file']] = page_readings(path, args.workers)
            if args.page_cache:
                args.page_cache.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
        found, counts = passages(source, path, choose(cache[source['file']]), keys)
        report.update(counts)
        report['documents_added'] += bool(found)
        added += found
        print(source['file'], len(found), source['title'], flush=True)
    report = dict(report)
    report['unavailable'] = missing
    report['passages_to_add'] = len(added)
    if not args.report_only and added:
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            parser.error('Less than 3 GB of free disk space')
        report['passages_before'], report['passages_after'] = build(args.index_dir, args.output_dir, added)
        (args.output_dir / 'staff_rules_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
