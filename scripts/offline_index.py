"""Offline full-text search over the local EPFO website circulars folder (no network, no tokens).

    # 1. Register PDFs, read text layers in full, queue every scanned page (--ocr-pages N limits it)
    python -m scripts.offline_index scan
    # 2. OCR the queued pages with local Tesseract (resumable; run in the background)
    python -m scripts.offline_index ocr --tessdata %USERPROFILE%/tessdata
    # 3. Search
    python -m scripts.offline_index search "not immediately realisable" --from 2014
    # 4. Copy all available pages into the pf-circular site data
    python -m scripts.offline_index export-pf-circular --repo ../pf-circular
    # Fresh OCR pass (e.g. after an OCR change): OCRed, skipped and thin-text pages; longer text wins
    python -m scripts.offline_index requeue
    python -m scripts.offline_index status

Set OFFLINE_INDEX_ROOT in .env to the website folder, or pass --root before the command.
The database is a data file: keep it out of git.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from epfo import offline_index as oi
from scripts.ocr_local_circulars import read_sql_rows

DEFAULT_DB_NAME = '_offline_index/circulars.sqlite'


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, help='EPFINDIA WEBSITE folder (default: OFFLINE_INDEX_ROOT)')
    parser.add_argument('--db', type=Path, help=f'index file (default <root>/{DEFAULT_DB_NAME})')
    sub = parser.add_subparsers(dest='cmd', required=True)

    p = sub.add_parser('scan', help='register PDFs, read text layers, queue scanned pages')
    p.add_argument('--sql', type=Path, help='circulars.sql (default <root>/circulars.sql)')
    p.add_argument('--ocr-pages', type=int, help='OCR only the first N scanned pages per document (default: all)')

    p = sub.add_parser('ocr', help='OCR queued pages with local Tesseract')
    p.add_argument('--tessdata', type=Path, help='folder with eng/hin .traineddata')
    p.add_argument('--tesseract', type=Path, help='tesseract.exe (default: standard Windows install)')
    p.add_argument('--limit', type=int, help='stop after this many pages')
    p.add_argument('--min-free-gb', type=float, default=1.5, help='pause while free RAM is below this')
    p.add_argument('--worker', default='0/1', help='k/n: this process takes documents with id %% n == k')

    p = sub.add_parser('search', help='search the index')
    p.add_argument('query')
    p.add_argument('--from', dest='year_from', type=int)
    p.add_argument('--to', dest='year_to', type=int)
    p.add_argument('--division')
    p.add_argument('--lang', choices=['en', 'hi'])
    p.add_argument('--limit', type=int, default=20)

    p = sub.add_parser('export-pf-circular', help='write available pages to pf-circular data/index-*.json')
    p.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2] / 'pf-circular')
    p.add_argument('--max-pages', type=int, help='Export only the first N pages (default: all)')

    sub.add_parser('requeue', help='queue OCRed, skipped and thin-text pages for a fresh OCR pass')
    sub.add_parser('status', help='counts of documents, pages and the OCR queue')

    args = parser.parse_args(argv)
    if getattr(args, 'max_pages', None) is not None and args.max_pages < 1:
        parser.error('--max-pages must be positive')
    if not args.root:
        load_dotenv()
        if not os.environ.get('OFFLINE_INDEX_ROOT'):
            parser.error('set OFFLINE_INDEX_ROOT in .env or pass --root with the EPFINDIA WEBSITE folder')
        args.root = Path(os.environ['OFFLINE_INDEX_ROOT'])
    db_path = args.db or args.root / DEFAULT_DB_NAME
    if args.cmd == 'scan':
        rows = read_sql_rows(args.sql or args.root / 'circulars.sql')
        with oi.connect(db_path) as db:
            print(oi.scan(db, args.root, rows, args.ocr_pages))
            print(oi.summary(db))
    elif args.cmd == 'ocr':
        oi.configure_tesseract(args.tessdata, args.tesseract)
        k, n = (int(x) for x in args.worker.split('/'))
        print(oi.ocr_queue(db_path, args.root, args.limit, args.min_free_gb, worker=k, workers=n))
    elif args.cmd == 'search':
        with oi.connect(db_path) as db:
            hits = oi.search(
                db, args.query, args.root, args.limit, args.year_from, args.year_to, args.division, args.lang
            )
        for h in hits:
            print(f'{h["date"] or "----------"}  {h["subject"] or "(no website entry)"}')
            print(f'    {h["ref_no"] or ""}  [{h["division"] or ""}]  page {h["page"]} ({h["method"]})')
            print(f'    {h["path"]}')
            print(f'    {h["snippet"]}\n')
        print(f'{len(hits)} document(s)')
    elif args.cmd == 'export-pf-circular':
        with oi.connect(db_path) as db:
            print(oi.export_pf_circular(db, args.repo, args.max_pages))
    elif args.cmd == 'requeue':
        with oi.connect(db_path) as db:
            print(oi.requeue(db, args.root))
            print(oi.summary(db))
    elif args.cmd == 'status':
        with oi.connect(db_path) as db:
            print(oi.summary(db))
    return 0


if __name__ == '__main__':
    sys.exit(main())
