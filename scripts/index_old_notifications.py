"""Add the old Gazette notifications and amending Acts held in the circulars mirror to the index.

    python scripts/index_old_notifications.py --report-only
    python scripts/index_old_notifications.py --output-dir <folder outside the repo>

The issuer's website kept about 220 Gazette notifications (G.S.R., S.O., S.R.O.) and amending
Acts from 1951 to 2005 in Circulars/OldCirculars_Notifications. They are not on its circulars
listing, so they never reached the index. The file name gives the number and date
(GSR1069_23091980.pdf is G.S.R. 1069 of 23.09.1980; ACT_401973_06091973.pdf is Act 40 of 1973).

Many of these PDFs are old scans whose embedded text is noise, so every page is also read with
Tesseract (English and Hindi), which replaces the PDF's own text where it reads clearly better.
A Gazette issue also prints other ministries' notices: only runs of text about provident funds,
pensions and deposit-linked insurance are kept. Chunks that are still unreadable, mostly figures
or repeated are left out and counted. Passages carry the physical page number. Notifications already in the index are skipped, so a second run adds nothing.
Copy the three staged files over vector_store/data_index/ only after reading the report.
"""

import argparse
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.add_missing_pages import (  # noqa: E402
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COMMON,
    HINDI_COMMON,
    MAX_DIGIT_SHARE,
    MIN_WORDS,
    build,
    is_prose,
    site_path,
    words,
)

FOLDER = 'Circulars/OldCirculars_Notifications'
SITE = 'https://www.epfindia.gov.in/site_docs/PDFs/'
OCR_DPI = 300
OCR_MARGIN = 1.15
NAME = re.compile(
    r'^(?P<kind>GSR|SO|SRO|ACT)_?(?P<number>[\dE_]+?)_(?P<day>\d\d)(?P<month>\d\d)(?P<year>(?:19|20)\d\d)(?:_Old)?\.pdf$',
    re.I,
)
KINDS = {'GSR': 'G.S.R.', 'SO': 'S.O.', 'SRO': 'S.R.O.'}
# File names that do not follow the pattern: (number, date or None, title).
IRREGULAR = {
    'GSR1456_291161.pdf': ('G.S.R. 1456', '29/11/1961', 'G.S.R. 1456 dated 29.11.1961'),
    'GSR1756_&_1757_12121962_1758_15121962.pdf': (
        'G.S.R. 1756, 1757 and 1758',
        '12/12/1962',
        'G.S.R. 1756 and 1757 dated 12.12.1962 and G.S.R. 1758 dated 15.12.1962',
    ),
    'GSR1873_23111963_1874_28_11_1963.pdf': (
        'G.S.R. 1873 and 1874',
        '23/11/1963',
        'G.S.R. 1873 dated 23.11.1963 and G.S.R. 1874 dated 28.11.1963',
    ),
    'GSR768_051965.pdf': ('G.S.R. 768', None, 'G.S.R. 768 (May 1965)'),
}
# What these notifications are about. A Gazette issue also prints other ministries' notices.
RELEVANT = re.compile(
    r"provident\s+funds?|family\s+pension|employees'?\s+pension|deposit[\s-]*linked|\(?19\s+of\s+1952\)?|"
    r'भविष्य\s*निधि|पेंशन|निक्षेप\s*सहबद्ध',
    re.I,
)
# Another instrument named in a chunk that is not about provident funds ends a relevant run.
OTHER = re.compile(r'\b(?:act|rules|regulations|order|scheme)\s*,?\s*(?:18|19|20)\d\d\b', re.I)
SUBJECT = re.compile(
    r"(?:the\s+)?(employees'?\s*(?:provident\s+funds?|family\s+pension|pension|deposit[\s-]*linked\s+insurance)"
    r"[\w\s&()'-]{0,60}?(?:scheme|act|fund|rules)\s*,?\s*(?:19|20)\d\d)",
    re.I,
)


def _date(token):
    """'16091976' as '16/09/1976', or None."""
    if not re.fullmatch(r'\d{8}', token):
        return None
    day, month, year = int(token[:2]), int(token[2:4]), int(token[4:])
    if 1 <= day <= 31 and 1 <= month <= 12 and 1900 <= year <= 2030:
        return f'{token[:2]}/{token[2:4]}/{token[4:]}'
    return None


def describe(filename):
    """(number, first date as dd/mm/yyyy, title) for a notification's file name, or None for any other file.

    GSR1427_16091976_1428_21091976.pdf holds G.S.R. 1427 of 16.09.1976 and G.S.R. 1428 of 21.09.1976;
    GSR1017_1018_22041969.pdf holds G.S.R. 1017 and 1018, both of 22.04.1969.
    """
    if filename in IRREGULAR:
        return IRREGULAR[filename]
    match = NAME.match(filename.replace(' ', ''))
    if not match:
        return None
    kind = match['kind'].upper()
    tokens = [t for t in re.split(r'[_&]+', filename.replace(' ', '')[len(match['kind']) : -4]) if t and t != 'Old']
    if kind == 'ACT':
        # ACT_401973_06091973: Act 40 of 1973; the date is the date of assent.
        number, day = tokens[0], _date(tokens[1])
        act, year = number[:-4].lstrip('0') or number, number[-4:]
        return f'Act No. {act} of {year}', day, f'Act No. {act} of {year} (assented {day.replace("/", ".")})'
    groups, pending = [], []
    for token in tokens:
        day = _date(token)
        if day:
            groups.append((pending, day))
            pending = []
        elif re.fullmatch(r'\d{1,4}E?', token):
            pending.append(re.sub(r'E$', '(E)', token))
        else:
            return None
    if pending or not groups:
        return None
    numbers = [n for group, _ in groups for n in group]
    label = f'{KINDS[kind]} {" and ".join(numbers)}'
    title = ' and '.join(f'{KINDS[kind]} {" and ".join(group)} dated {day.replace("/", ".")}' for group, day in groups)
    return label, groups[0][1], title


def subject(text):
    """The instrument a notification makes or amends, when its text names one legibly.

    An amending instrument ("... (Amendment) Scheme, 1973") is preferred to the one it amends.
    """
    # Words broken at the end of a printed line ("Pro- visions") are joined first.
    text = re.sub(r'(\w)-\s+([a-z])', r'\1\2', ' '.join((text or '').split()))
    found = [re.sub(r'\s+', ' ', m.group(1)).strip(' ,') for m in SUBJECT.finditer(text)]
    if not found:
        return None
    found = next((f for f in found if 'amendment' in f.casefold()), found[0])
    return found[0].upper() + found[1:]


def readability(text):
    found = words(text)
    if not found:
        return 0
    return sum(w in COMMON or w in HINDI_COMMON for w in found) + 0.01 * len(found)


def ocr_pages(images, workers):
    import pytesseract
    from PIL import Image

    from epfo.tesseract import configure

    configure()

    def read(png):
        return pytesseract.image_to_string(Image.open(io.BytesIO(png)), lang='eng+hin')

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(read, images))


def page_readings(path, workers=4):
    """[(page number, the PDF's own text, Tesseract's text)] for every page."""
    import pymupdf

    with pymupdf.open(path) as document:
        native = [page.get_text() for page in document]
        images = [page.get_pixmap(dpi=OCR_DPI).tobytes('png') for page in document]
    return [(number, own, ocr) for number, (own, ocr) in enumerate(zip(native, ocr_pages(images, workers)), 1)]


def choose(readings):
    """[(page number, text, method)]: the PDF's own text unless Tesseract reads clearly better.

    A born-digital page's own text is exact, so Tesseract must beat it by a margin; on an old
    scan the embedded text is noise and Tesseract wins easily.
    """
    pages = []
    for number, own, ocr in readings:
        if readability(ocr) > OCR_MARGIN * readability(own) + 1:
            pages.append((number, ocr, 'ocr_text'))
        else:
            pages.append((number, own, 'native_text'))
    return pages


def passages(path, filename, pages, held_keys):
    """[(text, metadata)] for one notification, and the counts behind them."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    number, day, title = describe(filename)
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    counts, kept, relevant = Counter(), [], False
    for page, text, method in pages:
        counts[f'pages_{method}'] += 1
        for chunk in splitter.split_text(text or ''):
            # A run of provident fund text starts at a chunk that names the subject and ends at a
            # chunk that names some other Act, Rules or Order without it.
            if RELEVANT.search(chunk):
                relevant = True
            elif OTHER.search(chunk):
                relevant = False
            if not relevant:
                counts['chunks_skipped_other_notices'] += 1
                continue
            kept.append((page, method, chunk))
    named = next((s for s in (subject(chunk) for _, _, chunk in kept) if s), None)
    if named and 'amendment' in named.casefold():
        title = f'{named}: {title}'
    elif named:
        # The Act or Scheme the notification is made under or amends; it is not the notification.
        title = f'{title} ({named})'
    link = SITE + f'{FOLDER}/{filename}'
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    added = []
    for page, method, chunk in kept:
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
                f'{title}\n{chunk}',
                {
                    'source_pdf': link,
                    'source_pdf_original_filename': filename,
                    'page_number': page,
                    'page_provenance': 'physical_pdf_page',
                    'total_pages': len(pages),
                    'serial_no': 'NOTIFICATION',
                    'title': title,
                    'circular_no': number,
                    'date': day or '',
                    'english_pdf_link': link,
                    'hindi_pdf_link': None,
                    'doc_type': 'gazette_notification',
                    'extraction_method': method,
                    'sha256': digest,
                    'added_by': 'old_notifications',
                },
            )
        )
    counts['passages'] = len(added)
    counts['subject_found'] = int(bool(named))
    return added, counts


def indexed_paths(passages_db):
    with sqlite3.connect(f'file:{Path(passages_db).as_posix()}?mode=ro', uri=True) as db:
        found = set()
        for (meta,) in db.execute('select metadata from passages'):
            meta = json.loads(meta)
            for key in ('english_pdf_link', 'source_pdf', 'hindi_pdf_link'):
                path = site_path(meta.get(key))
                if path:
                    found.add(path)
        return found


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
    parser.add_argument('--limit', type=int, help='Read only the first N notifications (for a trial)')
    parser.add_argument('--page-cache', type=Path, help='JSON file keeping both readings of each page between runs')
    parser.add_argument('--report-only', action='store_true', help='Read the notifications, count passages and stop')
    args = parser.parse_args()
    if not args.root:
        parser.error('Set OFFLINE_INDEX_ROOT in .env or pass --root')
    if not args.report_only and not args.output_dir:
        parser.error('--output-dir is required unless --report-only is given')
    folder = Path(args.root) / FOLDER
    held = indexed_paths(args.index_dir / 'faiss_index.passages.db')
    files = sorted(p for p in folder.iterdir() if describe(p.name))
    names = {p.name for p in files}
    # GSR910_23061965_Old.pdf is an earlier copy of GSR910_23061965.pdf.
    old = [p for p in files if p.stem.endswith('_Old') and p.name.replace('_Old', '') in names]
    files = [p for p in files if p not in old]
    cache = (
        json.loads(args.page_cache.read_text(encoding='utf-8')) if args.page_cache and args.page_cache.exists() else {}
    )
    report, added, keys = Counter(), [], set()
    report['files_not_notifications'] = sum(1 for p in folder.iterdir() if p.suffix.lower() == '.pdf') - len(names)
    report['earlier_copies_skipped'] = len(old)
    for path in files[: args.limit]:
        if f'{FOLDER}/{path.name}'.casefold() in held:
            report['already_indexed'] += 1
            continue
        if path.name not in cache:
            cache[path.name] = page_readings(path, args.workers)
            if args.page_cache:
                args.page_cache.write_text(json.dumps(cache, ensure_ascii=False), encoding='utf-8')
        found, counts = passages(path, path.name, choose(cache[path.name]), keys)
        report.update(counts)
        report['notifications_read'] += 1
        report['notifications_added'] += bool(found)
        added += found
        print(path.name, len(found), found[0][1]['title'] if found else '-', flush=True)
    report = dict(report)
    report['passages_to_add'] = len(added)
    if not args.report_only and added:
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            parser.error('Less than 3 GB of free disk space')
        report['passages_before'], report['passages_after'] = build(args.index_dir, args.output_dir, added)
        (args.output_dir / 'old_notifications_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
