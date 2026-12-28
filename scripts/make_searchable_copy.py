"""Write a searchable copy of the local EPFO mirror: scanned pages get an invisible OCR text layer.

The originals under OFFLINE_INDEX_ROOT are never modified. Other tools rely on their exact bytes: the offline
index notices changed files and would record OCR text as a native text layer, and scripts/resolve_pdf_links.py
matches CDN files by size. The copy goes to a sibling folder ("<root> (searchable)") with the same layout.

OCRmyPDF grafts Tesseract's text under the original page images. ``--redo-ocr`` reads the image areas of every
page, keeps visible text as it is and replaces any hidden OCR layer already in the file, so a scanned page with a
typed header or stamp is still read (``--skip-text`` would leave any page with some text alone); ``--optimize 0``
keeps the images as they are. ``--pdf-renderer sandwich`` keeps Hindi words searchable. Every PDF the offline index read is considered; ``--scanned-only`` limits the run to
files with pages the index found no text layer on (under 80 characters). Each file is written to a ``.part`` file and renamed, so a stopped
run resumes; results go to ``_searchable_log.jsonl`` in the output folder.

    python -m scripts.make_searchable_copy --sample 50 --tessdata %USERPROFILE%/tessdata   # pilot
    python -m scripts.make_searchable_copy --tessdata %USERPROFILE%/tessdata --workers 4  # everything scanned
    python -m scripts.make_searchable_copy --copy-rest                                    # add the other files
    python -m scripts.make_searchable_copy --missing --workers 3      # files the copy lacks, indexed or not
    python -m scripts.make_searchable_copy --redo-hindi --workers 3   # copies read in the order hin+eng

``--missing`` reads only the pages without text, because the meeting papers and annual reports added later hold about
100,000 pages, nearly all with text. ``--redo-hindi`` replaces a copy only when its new conversion succeeds.

Needs: ``pip install ocrmypdf`` (no Ghostscript for plain PDF output) and Tesseract with eng and hin data.
"""

import argparse
import json
import os
import random
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from dotenv import load_dotenv

from epfo.tesseract import WINDOWS_DEFAULT

INDEX = '_offline_index/circulars.sqlite'
LOG = '_searchable_log.jsonl'
MIN_TEXT = 20  # a page with fewer characters has no text worth searching


def scanned_documents(db_path, scanned_only=True):
    """(rel_path, lang, total_pages, text_pages, mean OCR confidence) for readable PDFs (or those with scanned pages)."""
    db = sqlite3.connect(f'file:{Path(db_path).as_posix()}?mode=ro', uri=True)
    # One pass over the page table: it is full-text indexed, so a per-document lookup would rescan it each time.
    conf = dict(db.execute("select doc_id, avg(conf) from pages where method like 'ocr%' group by doc_id").fetchall())
    docs = db.execute(
        'select id, rel_path, lang, total_pages, text_pages from documents '
        'where total_pages > 0 and error is null'
        + (' and text_pages < total_pages' if scanned_only else '')
        + ' order by rel_path'
    ).fetchall()
    db.close()
    return [(rel, lang, total, text, conf.get(str(i))) for i, rel, lang, total, text in docs]


def pilot_sample(rows, size, seed=7):
    """A spread of hard cases: English and Hindi scans, partly scanned files, poor scans, long files."""
    rng = random.Random(seed)
    groups = {
        'english_scan': [r for r in rows if r[1] != 'hi' and r[3] == 0 and r[2] <= 30],
        'hindi_scan': [r for r in rows if r[1] == 'hi' and r[3] == 0 and r[2] <= 30],
        'partly_scanned': [r for r in rows if 0 < r[3] < r[2]],
        'poor_scan': [r for r in rows if r[4] is not None and r[4] < 60],
        'long': [r for r in rows if r[2] > 30],
        'has_text': [r for r in rows if r[3] == r[2]],
    }
    share = {
        'english_scan': 0.3,
        'hindi_scan': 0.15,
        'partly_scanned': 0.15,
        'poor_scan': 0.15,
        'long': 0.1,
        'has_text': 0.15,
    }
    chosen, seen = [], set()
    for name, items in groups.items():
        want = max(1, round(size * share[name]))
        for row in rng.sample(items, min(want, len(items))):
            if row[0] not in seen:
                seen.add(row[0])
                chosen.append((name, row))
    return chosen[:size]


def languages(lang, english):
    return 'eng+hin' if lang == 'hi' else english


def convert(source, target, lang, timeout, pages=None):
    """Run OCRmyPDF on one file (or only the given pages) into target; returns (status, detail, seconds)."""
    started = time.monotonic()
    try:
        if pages == []:
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + '.part')
            shutil.copy2(source, part)
            part.replace(target)
            status, detail = 'copied_has_text', ''
        else:
            status, detail = _convert(source, target, lang, timeout, pages)
    except OSError as error:  # for example the copy is open in a PDF reader; the rest of the run goes on
        status, detail = 'error_file', str(error)
    return status, detail, round(time.monotonic() - started, 1)


def _convert(source, target, lang, timeout, pages=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + '.part')
    command = [
        sys.executable,
        '-m',
        'ocrmypdf',
        '--redo-ocr',
        # Tesseract's own PDF writer: the other renderers split Devanagari words with control characters,
        # so a search for कर्मचारी would not find them.
        '--pdf-renderer',
        'sandwich',
        '--output-type',
        'pdf',
        '--optimize',
        '0',
        '--jobs',
        '1',
        '--tesseract-timeout',
        '300',
        '-l',
        lang,
        *(['--pages', ','.join(map(str, pages))] if pages else []),
        str(source),
        str(part),
    ]
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=timeout, encoding='utf-8')
    except subprocess.TimeoutExpired:
        part.unlink(missing_ok=True)
        return 'timeout', ''
    if done.returncode == 0 and part.is_file():
        part.replace(target)
        return 'ok', ''
    part.unlink(missing_ok=True)
    # 6: the file already has text on every page (nothing to do); copy it unchanged.
    if done.returncode == 6:
        shutil.copy2(source, target)
        return 'copied_has_text', ''
    # A digitally signed file (the Gazette's): adding a text layer would invalidate the signature, and
    # these carry text already. Keep the original.
    if 'signature' in (done.stderr or '').lower():
        shutil.copy2(source, target)
        return 'copied_signed', ''
    return f'error_{done.returncode}', (done.stderr or '').strip().splitlines()[-1:][0] if done.stderr else ''


def text_chars(path):
    """Characters of extractable text per page, or None if the file cannot be read."""
    try:
        import pymupdf

        with pymupdf.open(path) as doc:
            return [len(page.get_text()) for page in doc]
    except Exception:
        return None


def failed_files(output):
    """Files whose latest conversion ended in an error or a timeout, from the run log."""
    latest = {}
    log = output / LOG
    if log.exists():
        for line in log.read_text(encoding='utf-8').splitlines():
            if line.strip():
                entry = json.loads(line)
                latest[entry['file']] = entry['status']
    return {rel for rel, status in latest.items() if status.startswith('error') or status == 'timeout'}


def misread_hindi(output):
    """Files whose last good conversion used hin+eng, the order that drops digits from dates."""
    good = {}
    for line in (output / LOG).read_text(encoding='utf-8').splitlines():
        if line.strip():
            entry = json.loads(line)
            if entry['status'] == 'ok':
                good[entry['file']] = entry['lang']
    return {rel for rel, lang in good.items() if lang == 'hin+eng'}


def missing_files(root, output):
    """Relative paths of the mirror's files that the copy lacks."""
    paths = (p for p in root.rglob('*') if p.is_file())
    rels = (p.relative_to(root).as_posix() for p in paths)
    return sorted(r for r in rels if not r.startswith('_offline_index/') and not (output / r).exists())


def missing_job(root, rel):
    """(row as from scanned_documents, pages to read) for a file that may not be in the offline index."""
    counts = (text_chars(root / rel) or []) if rel.lower().endswith('.pdf') else []
    unread = [n for n, count in enumerate(counts, 1) if count < MIN_TEXT]
    return (rel, 'en', len(counts), len(counts) - len(unread), None), unread


def copy_rest(root, output, db_path):
    """Copy files that need no OCR, and the originals of files that could not be converted, so the copy is a
    complete mirror. Files still waiting for conversion are left alone, so this is safe during a run."""
    scanned = {r[0] for r in scanned_documents(db_path, scanned_only=False)} - failed_files(output)
    copied = 0
    for path in root.rglob('*'):
        rel = path.relative_to(root).as_posix()
        if not path.is_file() or rel.startswith('_offline_index/') or rel in scanned:
            continue
        target = output / rel
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied += 1
    return copied


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, help='the mirror folder (default: OFFLINE_INDEX_ROOT in .env)')
    p.add_argument('--output', type=Path, help='default: "<root> (searchable)" beside it')
    p.add_argument('--tessdata', type=Path, help='folder with eng/hin .traineddata and configs/')
    p.add_argument('--english-lang', default='eng+hin', help='Tesseract languages for English files')
    p.add_argument('--sample', type=int, help='pilot: convert a spread of this many hard cases')
    p.add_argument('--limit', type=int, help='convert at most this many files this run')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--timeout', type=int, default=3600, help='seconds per file')
    p.add_argument(
        '--copy-rest',
        action='store_true',
        help='copy the files that need no OCR, and the originals of files that failed',
    )
    p.add_argument('--scanned-only', action='store_true', help='only files with pages lacking a text layer')
    p.add_argument('--missing', action='store_true', help='add every file the copy lacks; read pages without text')
    p.add_argument('--redo-hindi', action='store_true', help='convert again the files read as hin+eng')
    args = p.parse_args(argv)
    if not args.root:
        load_dotenv()
        if not os.environ.get('OFFLINE_INDEX_ROOT'):
            p.error('set OFFLINE_INDEX_ROOT in .env or pass --root')
        args.root = Path(os.environ['OFFLINE_INDEX_ROOT'])
    root = args.root.resolve()
    output = (args.output or root.with_name(root.name + ' (searchable)')).resolve()
    if output == root or root in output.parents:
        p.error('the output must be outside the mirror')
    if args.tessdata:
        os.environ['TESSDATA_PREFIX'] = str(args.tessdata)
    # Files already run in parallel; one Tesseract thread each avoids them competing for cores.
    os.environ.setdefault('OMP_THREAD_LIMIT', '1')
    # OCRmyPDF runs `tesseract` from PATH; add the default Windows install when it is not there.
    if shutil.which('tesseract') is None and WINDOWS_DEFAULT.exists():
        os.environ['PATH'] = str(WINDOWS_DEFAULT.parent) + os.pathsep + os.environ.get('PATH', '')
    db_path = root / INDEX
    output.mkdir(parents=True, exist_ok=True)
    if args.copy_rest:
        print(f'Copied {copy_rest(root, output, db_path)} files that need no OCR into {output}')
        return

    only = {}
    if args.missing:
        found = [missing_job(root, rel) for rel in missing_files(root, output)]
        only = {row[0]: unread for row, unread in found}
        jobs = [('missing', row) for row, _ in found]
    elif args.redo_hindi:
        wanted = misread_hindi(output)
        jobs = [('redo_hindi', r) for r in scanned_documents(db_path, scanned_only=False) if r[0] in wanted]
    else:
        rows = scanned_documents(db_path, scanned_only=args.scanned_only)
        jobs = pilot_sample(rows, args.sample) if args.sample else [('all', r) for r in rows]
        jobs = [(g, r) for g, r in jobs if not (output / r[0]).exists()]
    if args.limit:
        jobs = jobs[: args.limit]
    pages = sum(r[2] for _, r in jobs)
    print(f'{len(jobs)} files ({pages} pages) to convert into {output}')
    lock, started, done_pages = Lock(), time.monotonic(), 0
    with (output / LOG).open('a', encoding='utf-8') as log, ThreadPoolExecutor(args.workers) as pool:
        futures = {}
        for group, (rel, lang, total, text_pages, conf) in jobs:
            lang_used = languages(lang, args.english_lang)
            future = pool.submit(convert, root / rel, output / rel, lang_used, args.timeout, only.get(rel))
            futures[future] = (group, rel, lang_used, total, text_pages, conf)
        for n, future in enumerate(as_completed(futures), 1):
            group, rel, lang_used, total, text_pages, conf = futures[future]
            status, detail, seconds = future.result()
            entry = dict(
                file=rel,
                group=group,
                lang=lang_used,
                pages=total,
                text_pages=text_pages,
                index_conf=round(conf, 1) if conf is not None else None,
                status=status,
                detail=detail or None,
                seconds=seconds,
                size_in=(root / rel).stat().st_size,
                size_out=(output / rel).stat().st_size if (output / rel).exists() else None,
                chars_before=text_chars(root / rel),
                chars_after=text_chars(output / rel) if (output / rel).exists() else None,
            )
            with lock:
                log.write(json.dumps(entry, ensure_ascii=False) + '\n')
                log.flush()
                done_pages += total
            if n % 25 == 0 or n == len(jobs):
                rate = done_pages / max(1.0, time.monotonic() - started)
                print(f'  {n}/{len(jobs)} files, {done_pages}/{pages} pages, {rate:.2f} pages/s', flush=True)


if __name__ == '__main__':
    main()
