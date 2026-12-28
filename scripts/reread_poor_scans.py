"""Read the indexed circulars' badly scanned pages again, in English and Hindi and turned upright.

    python scripts/reread_poor_scans.py            # continues where it stopped
    python scripts/reread_poor_scans.py --hindi    # the Hindi files' scans, whatever their confidence
    python scripts/add_missing_pages.py --reread <root>/_offline_index/reread/poor_scans.sqlite --output-dir <folder>

The offline index reads a file with an English name in English only, so Hindi and sideways pages in
it come out as nonsense with a low confidence. This writes better text for those pages to a separate
file; neither the offline index nor the search index is changed. It needs Tesseract with the
English, Hindi and orientation (osd) data, and takes a few seconds a page. Printed text is
reliable; stamped dates and handwriting often are not.

Hindi files were first read with the languages in the order hin+eng, which drops digits from dates
without lowering the confidence, so --hindi reads all of those pages again, into hindi_scans.sqlite.
"""

import argparse
import os
import re
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.add_missing_pages import MIN_OCR_CONFIDENCE, MIN_REREAD_WORDS, indexed_circulars  # noqa: E402

DPI = 300
MAX_PIXELS = 9000
BATCH = 12
TIMEOUT = 300
SCHEMA = (
    'create table if not exists pages (doc_id integer, rel_path text, page_no integer, old_conf real, text text, '
    'conf real, words integer, rotation integer, hindi_share real, error text, primary key (doc_id, page_no))'
)


def page_image(path, page_no):
    import pymupdf
    from PIL import Image

    with pymupdf.open(path) as document:
        page = document[page_no - 1]
        inches = max(page.rect.width, page.rect.height, 72) / 72
        px = page.get_pixmap(dpi=min(DPI, int(MAX_PIXELS / inches)), colorspace=pymupdf.csGRAY)
        return Image.frombytes('L', (px.width, px.height), px.samples)


def read(image, config='--psm 3'):
    """(text, mean word confidence, words)"""
    import pytesseract

    found = pytesseract.image_to_data(
        image, lang='eng+hin', config=config, output_type=pytesseract.Output.DICT, timeout=TIMEOUT
    )
    lines, confidences = {}, []
    for i, word in enumerate(found['text']):
        if word.strip() and float(found['conf'][i]) >= 0:
            key = (found['block_num'][i], found['par_num'][i], found['line_num'][i])
            lines.setdefault(key, []).append(word)
            confidences.append(float(found['conf'][i]))
    text, last = [], None
    for key in sorted(lines):
        if last and key[:2] != last[:2]:
            text.append('')
        text.append(' '.join(lines[key]))
        last = key
    return '\n'.join(text), sum(confidences) / max(1, len(confidences)), len(confidences)


def _score(reading):
    return reading[1] * min(reading[2], 50)


def best_reading(image):
    """The best (reading, rotation) of the page as it is, turned, or with its background removed."""
    import pytesseract

    from scripts.ocr_local_circulars import flatten_background

    best, rotation = read(image), 0
    if best[1] >= MIN_OCR_CONFIDENCE and best[2] >= MIN_REREAD_WORDS:
        return best, rotation
    angles = [90, 270]
    try:
        found = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
        if found['rotate'] and found['orientation_conf'] > 1.5:
            angles = [found['rotate']]
    except pytesseract.TesseractError:
        pass  # too few letters to tell
    for angle in angles:
        turned = read(image.rotate(-angle, expand=True))
        if _score(turned) > _score(best):
            best, rotation = turned, angle
    if best[2] < MIN_REREAD_WORDS:
        flat = read(flatten_background(image), '--psm 6')
        if _score(flat) > _score(best):
            best, rotation = flat, 0
    return best, rotation


def reread(root, job):
    document, path, page, _ = job
    try:
        (text, confidence, count), rotation = best_reading(page_image(Path(root) / path, page))
        hindi, latin = len(re.findall('[\u0900-\u097f]', text)), len(re.findall('[A-Za-z]', text))
        return (*job, text, round(confidence, 1), count, rotation, round(hindi / max(1, hindi + latin), 2), None)
    except Exception as error:  # one damaged file must not stop the run; failed pages are tried again next time
        return (*job, '', 0, 0, 0, 0, repr(error)[:300])


def poor_pages(offline_db, circulars):
    with closing(sqlite3.connect(f'file:{Path(offline_db).as_posix()}?mode=ro', uri=True)) as db:
        paths = {
            number: path
            for number, path in db.execute("select id, rel_path from documents where lang = 'en'")
            if path.casefold() in circulars
        }
        return [
            (number, paths[number], page, float(confidence))
            for number, page, method, confidence in db.execute(
                'select cast(doc_id as integer), cast(page_no as integer), method, conf from pages order by 1, 2'
            )
            if number in paths
            and method != 'text'
            and confidence is not None
            and float(confidence) < MIN_OCR_CONFIDENCE
        ]


def hindi_pages(offline_db, first=()):
    """Pages read as hin+eng, those of the circulars in ``first`` (lower-case paths) before the rest."""
    with closing(sqlite3.connect(f'file:{Path(offline_db).as_posix()}?mode=ro', uri=True)) as db:
        paths = dict(db.execute('select id, rel_path from documents'))
        jobs = [
            (number, paths[number], page, None if confidence is None else float(confidence))
            for number, page, confidence in db.execute(
                'select cast(doc_id as integer), cast(page_no as integer), conf from pages '
                "where method = 'ocr_hin_eng' order by 1, 2"
            )
            if number in paths
        ]
    return sorted(jobs, key=lambda job: job[1].casefold() not in first)


def main():
    from dotenv import load_dotenv

    from epfo import tesseract

    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=os.environ.get('OFFLINE_INDEX_ROOT'), help='Folder of the offline index')
    parser.add_argument('--limit', type=int, default=0, help='Read at most this many pages (0 = all)')
    parser.add_argument('--workers', type=int, default=3, help='Pages read at once; each needs several hundred MB')
    parser.add_argument('--hindi', action='store_true', help='Read the pages first read as hin+eng')
    args = parser.parse_args()
    if not args.root:
        parser.error('Set OFFLINE_INDEX_ROOT in .env or pass --root')
    tesseract.configure()
    os.environ['OMP_THREAD_LIMIT'] = '1'
    folder = Path(args.root) / '_offline_index'
    (folder / 'reread').mkdir(exist_ok=True)
    find, name = (hindi_pages, 'hindi_scans.sqlite') if args.hindi else (poor_pages, 'poor_scans.sqlite')
    jobs = find(
        folder / 'circulars.sqlite', indexed_circulars(ROOT / 'vector_store/data_index/faiss_index.passages.db')
    )
    with closing(sqlite3.connect(folder / 'reread' / name)) as out:
        out.execute(SCHEMA)
        done = set(out.execute('select doc_id, page_no from pages where error is null'))
        jobs = [job for job in jobs if (job[0], job[2]) not in done]
        jobs = jobs[: args.limit] if args.limit else jobs
        print(f'{len(done)} pages done, {len(jobs)} to read', flush=True)
        with ThreadPoolExecutor(args.workers) as pool:
            for start in range(0, len(jobs), BATCH):
                rows = list(pool.map(lambda job: reread(args.root, job), jobs[start : start + BATCH]))
                out.executemany('insert or replace into pages values (?,?,?,?,?,?,?,?,?,?)', rows)
                out.commit()
                print(f'{start + len(rows)}/{len(jobs)}', flush=True)
        good = out.execute(
            'select count(*) from pages where conf >= ? and words >= ?', (MIN_OCR_CONFIDENCE, MIN_REREAD_WORDS)
        ).fetchone()[0]
        print(f'{good} pages are now readable', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
