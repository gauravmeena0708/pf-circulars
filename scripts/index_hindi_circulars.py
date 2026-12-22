"""Add listed circulars that never reached the search index, most of them issued only in Hindi.

    python scripts/index_hindi_circulars.py --page-cache <file> --report-only
    python scripts/index_hindi_circulars.py --page-cache <file> --output-dir <folder outside the repo>

The first import followed each record's English PDF link, so circulars listed with a Hindi link only
were left out. Their page texts are in the local offline index (scripts/offline_index.py). Many of
these PDFs carry a text layer in an old Hindi font that comes out as Latin letters, so every page
with its own text, and every page read with low confidence, is read again with Tesseract in Hindi and
English; the PDF's own text is kept where it reads as well.

Right to Information replies are left out, because they name the private people who applied. So are
"copy to" lists, unreadable scans, pages of figures, lists of names or addresses, and personal contact details. Passages carry
the physical page number. Circulars already in the index are skipped, so a second run adds nothing.
Copy the three staged files over vector_store/data_index/ only after reading the report.
"""

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.add_missing_pages import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COPIED,
    COPY_LIST,
    MAX_DIGIT_SHARE,
    MIN_OCR_CONFIDENCE,
    MIN_REREAD_WORDS,
    MIN_WORDS,
    RTI,
    TITLE_LENGTH,
    build,
    is_prose,
    site_path,
    words,
)
from scripts.index_old_notifications import OCR_MARGIN, readability  # noqa: E402

LINKS = ('english_pdf_link', 'hindi_pdf_link')
BATCH = 24
# Contact lists of training centres: mobile numbers and personal e-mail addresses of named people.
CONTACT = re.compile(r'(?<!\d)[6-9]\d{9}(?!\d)|@\s?(?:gmail|yahoo|rediff\w*|hotmail|outlook)\b', re.I)
# A Hindi font without a proper character map yields stray letters such as those in "Ǒदã लȣ".
STRAY = re.compile('[\u0080-\u024f\u0370-\u03ff]')
MAX_STRAY_SHARE = 0.01


def _name(link):
    return re.sub(r'\W+', '', (link or '').replace('%20', ' ').replace('\\', '/').rsplit('/', 1)[-1].casefold())


def _title(title):
    return re.sub(r'\W+', '', (title or '').casefold())


def held_circulars(passages_db):
    """(file names, titles, passage keys) in the index. A retired-site file name identifies one circular."""
    names, titles, keys = set(), set(), set()
    with sqlite3.connect(f'file:{Path(passages_db).as_posix()}?mode=ro', uri=True) as db:
        for text, raw in db.execute('select text, metadata from passages'):
            meta = json.loads(raw)
            for field in (*LINKS, 'source_pdf', 'source_pdf_original_filename', 'source_url', 'original_source_url'):
                if meta.get(field):
                    names.add(_name(meta[field]))
            titles.add(_title(meta.get('title')))
            keys.add(hash(tuple(words(text))))
    return names, titles, keys


def missing_circulars(records, names, titles):
    """Listed circulars with a retired-site PDF of which neither the file nor the title is indexed."""
    for record in records:
        links = [link.strip() for link in (record.get(field) for field in LINKS) if link]
        paths = [(site_path(link), link) for link in links]
        if not any(path for path, _ in paths) or any(_name(link) in names for link in links):
            continue
        if _title(record.get('title')) in titles:
            continue
        yield record, next((path, link) for path, link in paths if path)


def offline_documents(offline_db):
    """({path: (id, stored path, pages)}, {file name: [path]}) of the local mirror."""
    by_path, by_name = {}, defaultdict(list)
    with sqlite3.connect(f'file:{Path(offline_db).as_posix()}?mode=ro', uri=True) as db:
        for number, path, total in db.execute('select id, rel_path, total_pages from documents'):
            by_path[path.casefold()] = (number, path, total)
            by_name[_name(path)].append(path.casefold())
    return by_path, by_name


def needs_reading(method, confidence):
    return method == 'text' or confidence is None or float(confidence) < MIN_OCR_CONFIDENCE


def broken_hindi(text):
    return len(STRAY.findall(text)) > MAX_STRAY_SHARE * len(text)


def choose(method, confidence, body, again):
    """(text, extraction method) of a page, or None when no reading of it is good enough.

    ``again`` is the second reading as (text, confidence, words).
    """
    if not needs_reading(method, confidence):
        return body, 'ocr_text'
    text, sure, count = again
    good = sure >= MIN_OCR_CONFIDENCE and count >= MIN_REREAD_WORDS
    usable = method == 'text' and is_prose(body) and not broken_hindi(body)
    if usable and not (good and readability(text) > OCR_MARGIN * readability(body) + 1):
        return body, 'native_text'
    return (text, 'ocr_text') if good else None


def passages(record, link, total, pages, held_keys):
    """[(text, metadata)] for one circular from [(page number, text, method)], and the counts behind them."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    counts, added = Counter(), []
    title = ' '.join((record.get('title') or '').split())[:TITLE_LENGTH]
    meta = {key: record[key] for key in COPIED if record.get(key) is not None}
    meta.update(source_pdf=link, source_pdf_original_filename=link.rsplit('/', 1)[-1])
    for page, text, method in pages:
        copies = COPY_LIST.search(text)
        for chunk in splitter.split_text(text[: copies.start()] if copies else text):
            if len(words(chunk)) < MIN_WORDS:
                counts['chunks_too_short'] += 1
                continue
            letters = sum(c.isalpha() for c in chunk)
            digits = sum(c.isdigit() for c in chunk)
            if digits > MAX_DIGIT_SHARE * (letters + digits):
                counts['chunks_skipped_figures'] += 1
                continue
            if CONTACT.search(chunk):
                counts['chunks_skipped_contacts'] += 1
                continue
            if not is_prose(chunk):
                counts['chunks_skipped_unreadable_or_list'] += 1
                continue
            passage = f'{title}\n{chunk}' if title else chunk
            key, bare = hash(tuple(words(passage))), hash(tuple(words(chunk)))
            if key in held_keys or bare in held_keys:
                counts['chunks_skipped_repeated'] += 1
                continue
            held_keys.update((key, bare))
            added.append(
                (
                    passage,
                    {
                        **meta,
                        'page_number': page,
                        'page_provenance': 'physical_pdf_page',
                        'total_pages': total,
                        'extraction_method': method,
                        'added_by': 'hindi_circulars',
                    },
                )
            )
    return added, counts


def read_again(root, jobs, cache, cache_file, workers):
    """Read each (path, page) with Tesseract unless the cache holds it. Failed pages are retried next run."""
    from epfo import tesseract
    from scripts.reread_poor_scans import best_reading, page_image

    tesseract.configure()
    limit = os.environ.get('OMP_THREAD_LIMIT')
    os.environ['OMP_THREAD_LIMIT'] = '1'  # one thread for each Tesseract run

    def read(job):
        try:
            return best_reading(page_image(Path(root) / job[0], job[1]))[0]
        except Exception as error:  # one damaged page must not stop the run
            print(f'FAILED {job}: {error!r}', flush=True)
            return None

    jobs = [job for job in jobs if f'{job[0]}#{job[1]}' not in cache]
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(jobs), BATCH):
            part = jobs[start : start + BATCH]
            cache.update({f'{p}#{n}': found for (p, n), found in zip(part, pool.map(read, part)) if found})
            if cache_file:
                cache_file.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
            print(f'read {start + len(part)}/{len(jobs)} pages', flush=True)
    # Left in place, the limit would also slow the embedding model to one thread.
    if limit is None:
        del os.environ['OMP_THREAD_LIMIT']
    else:
        os.environ['OMP_THREAD_LIMIT'] = limit
    return cache


def main():
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=os.environ.get('OFFLINE_INDEX_ROOT'), help='Folder of the circulars mirror')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) // 2), help='Tesseract runs')
    parser.add_argument('--page-cache', type=Path, help='JSON file keeping second readings between runs')
    parser.add_argument('--report-only', action='store_true', help='Read the circulars, count passages and stop')
    args = parser.parse_args()
    if not args.root:
        parser.error('Set OFFLINE_INDEX_ROOT in .env or pass --root')
    if not args.report_only and not args.output_dir:
        parser.error('--output-dir is required unless --report-only is given')

    names, titles, keys = held_circulars(args.index_dir / 'faiss_index.passages.db')
    records = json.loads((ROOT / 'circular-data.json').read_text(encoding='utf-8'))
    offline = Path(args.root) / '_offline_index' / 'circulars.sqlite'
    by_path, by_name = offline_documents(offline)
    report, chosen = Counter(), {}
    for record, (path, link) in missing_circulars(records, names, titles):
        if RTI.search(f'{record.get("title")} {link}'):
            report['circulars_skipped_rti'] += 1
            continue
        if path not in by_path and len(by_name[_name(link)]) == 1:
            path = by_name[_name(link)][0]  # listed under a folder that the mirror does not have
        if path not in by_path:
            report['circulars_not_in_mirror'] += 1
            print('not in mirror:', link)
            continue
        chosen.setdefault(by_path[path][0], (record, link, by_path[path][1], by_path[path][2]))
    pages = defaultdict(list)
    with sqlite3.connect(f'file:{offline.as_posix()}?mode=ro', uri=True) as db:
        for number, page, body, method, confidence in db.execute(
            'select cast(doc_id as integer), cast(page_no as integer), body, method, conf from pages order by 1, 2'
        ):
            if number in chosen:
                pages[number].append((page, body or '', method, confidence))
    jobs = [(chosen[n][2], page) for n in pages for page, _, method, sure in pages[n] if needs_reading(method, sure)]
    cache = {}
    if args.page_cache and args.page_cache.exists():
        cache = json.loads(args.page_cache.read_text(encoding='utf-8'))
    read_again(args.root, jobs, cache, args.page_cache, args.workers)

    added = []
    for number, (record, link, path, total) in chosen.items():
        readable = []
        for page, body, method, confidence in pages[number]:
            found = choose(method, confidence, body, cache.get(f'{path}#{page}') or ('', 0, 0))
            report[f'pages_{found[1]}' if found else 'pages_skipped_unreadable'] += 1
            if found:
                readable.append((page, *found))
        new, counts = passages(record, link, total, readable, keys)
        report.update(counts)
        report['circulars_added' if new else 'circulars_without_usable_text'] += 1
        if not new:
            print('no usable text:', link)
        added += new
    report = dict(report, passages_to_add=len(added))
    if not args.report_only and added:
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            parser.error('Less than 3 GB of free disk space')
        report['passages_before'], report['passages_after'] = build(args.index_dir, args.output_dir, added)
        (args.output_dir / 'hindi_circulars_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
