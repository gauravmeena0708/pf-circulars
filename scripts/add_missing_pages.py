"""Add the parts of already indexed circulars that the search index does not hold.

Much of the collection was first indexed from text that stopped after the opening page or two.
This reads the full page texts from the local offline index (scripts/offline_index.py), finds
the passages an indexed circular lacks, and writes a staged index with them appended:

    python scripts/add_missing_pages.py --report-only
    python scripts/add_missing_pages.py --output-dir <folder outside the repo>

Nothing already indexed is changed or renumbered, and a second run finds nothing to add.
With --reread, pages the offline index read badly are taken from the second reading made by
scripts/reread_poor_scans.py, which knows Hindi and sideways pages. Right to Information papers
and the "copy to" lists at the end of letters are left out of that text.

Added passages carry the physical page number of the PDF. Circulars that are not in the index,
badly read scans, pages of figures and repeated pages are left out and counted in the report.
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
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100
# A chunk is held already when this share of its three-word sequences is in the circular's passages.
HELD_SHARE = 0.35
MIN_WORDS = 12
MIN_OCR_CONFIDENCE = 60
MAX_DIGIT_SHARE = 0.4
TITLE_LENGTH = 160
# Sentences are full of these; misread Hindi scans and lists of names have almost none.
COMMON = frozenset(
    'the of and to in for is be by with or on as at that this are shall may from which not any has have will it an was '
    'were if under all such their other been per no'.split()
)
MIN_COMMON_SHARE = 0.08
HINDI_COMMON = frozenset(
    'के का की को में से है हैं पर और तथा एवं या यह इस कि जो ने द्वारा लिए अनुसार किया जाए जाता गया गई गए होगा नहीं '
    'भी तो ही कर करने होने उक्त किसी अपने साथ अन्य'.split()
)
# Lower than for English: the letterhead printed above every letter has few of these words.
MIN_HINDI_COMMON_SHARE = 0.06
MIN_REREAD_WORDS = 15
# Applications and replies name private people and their addresses.
RTI = re.compile(r'(?<![a-z])rti(?![a-z])|right\s+to\s+information|सूचना\s+(?:का|के)\s+अधिकार', re.I)
COPY_LIST = re.compile(r'^\W*(?:\d+\W+)?(?:प्रतिलिपि|copy\s*(?:to\b|forwarded))', re.I | re.M)
# Native tables (jurisdictions, rates) are useful, but a long list must not swamp the index.
MAX_TABLE_CHUNKS = 20
# scripts/index_old_notifications.py indexes these: it reads past their broken text layer and keeps only the
# provident fund notices of each Gazette issue. Comparing their raw pages here would re-add what it left out.
OLD_NOTIFICATIONS = 'circulars/oldcirculars_notifications/'
SITE_PATH = re.compile(r'/site_docs/PDFs/(Circulars/.+\.pdf)$', re.I)
COPIED = (
    'source_pdf',
    'source_pdf_original_filename',
    'serial_no',
    'title',
    'circular_no',
    'date',
    'english_pdf_link',
    'hindi_pdf_link',
    'division',
    'sub_division',
    'doc_type',
)


def words(text):
    return re.findall(r'[a-z0-9ऀ-ॿ]+', (text or '').casefold())


def sequences(text):
    found = words(text)
    return {hash(tuple(found[i : i + 3])) for i in range(len(found) - 2)}


def is_prose(text):
    """True for readable sentences in English or Hindi."""
    found = words(text)
    hindi = [w for w in found if '\u0900' <= w[0] <= '\u097f']
    if len(hindi) > len(found) / 2:
        return sum(w in HINDI_COMMON for w in hindi) >= MIN_HINDI_COMMON_SHARE * len(hindi)
    return sum(w in COMMON for w in found) >= MIN_COMMON_SHARE * len(found)


def site_path(link):
    """'circulars/y2020-2021/x.pdf' for a link on the retired site: the path of the local copy."""
    match = SITE_PATH.search(unquote((link or '').strip()))
    return match.group(1).casefold() if match else None


def _number(meta):
    number = re.sub(r'^(?:ho)?no', '', re.sub(r'[^a-z0-9]', '', (meta.get('circular_no') or '').casefold()))
    return number if len(number) >= 6 else None


def indexed_circulars(passages_db):
    """{local path: (metadata to copy, three-word sequences held)} for every indexed circular."""
    from epfo.currency import parse_issue_date

    circulars, held, by_number = {}, defaultdict(set), defaultdict(set)
    with sqlite3.connect(f'file:{Path(passages_db).as_posix()}?mode=ro', uri=True) as db:
        for text, raw in db.execute('select text, metadata from passages order by id'):
            meta = json.loads(raw)
            found = sequences(text)
            path = site_path(meta.get('english_pdf_link')) or site_path(meta.get('source_pdf'))
            number = _number(meta)
            # A policy history may hold the same circular in full under its new link.
            same = (number, parse_issue_date(meta.get('date'))) if number else None
            if same:
                by_number[same] |= found
            if path:
                if path not in circulars:
                    circulars[path] = ({k: meta[k] for k in COPIED if meta.get(k) is not None}, same)
                held[path] |= found
    return {path: (meta, held[path] | by_number.get(same, set())) for path, (meta, same) in circulars.items()}


def reread_pages(reread_db):
    """{(local path, page): text} for the poor scans that were read well the second time."""
    with sqlite3.connect(f'file:{Path(reread_db).as_posix()}?mode=ro', uri=True) as db:
        rows = db.execute(
            'select rel_path, page_no, text from pages where error is null and conf >= ? and words >= ?',
            (MIN_OCR_CONFIDENCE, MIN_REREAD_WORDS),
        )
        return {(path.casefold(), page): text for path, page, text in rows}


def missing_passages(offline_db, circulars, reread=None):
    """Return ([(text, metadata)], counts). Pages are read in document order."""
    reread = reread or {}
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    counts, added, seen, touched, pages_added, tables = Counter(), [], set(), set(), set(), Counter()
    with sqlite3.connect(f'file:{Path(offline_db).as_posix()}?mode=ro', uri=True) as db:
        documents = {}
        for number, path, total in db.execute("select id, rel_path, total_pages from documents where lang = 'en'"):
            if path.casefold().startswith(OLD_NOTIFICATIONS):
                counts['documents_left_to_old_notifications'] += 1
            elif path.casefold() in circulars:
                documents[number] = (path.casefold(), total)
            else:
                counts['documents_not_in_index'] += 1
        rows = db.execute(
            'select cast(doc_id as integer), cast(page_no as integer), body, method, conf from pages order by 1, 2'
        )
        for document, page, body, method, confidence in rows:
            if document not in documents:
                continue
            path, total = documents[document]
            meta, held = circulars[path]
            counts['pages_compared'] += 1
            ocr = method != 'text'
            if ocr and confidence is not None and float(confidence) < MIN_OCR_CONFIDENCE:
                body = reread.get((path, page))
                if body is None:
                    counts['pages_skipped_poor_scan'] += 1
                    continue
                if RTI.search(f'{path} {meta.get("title")} {body}'):
                    counts['pages_skipped_rti'] += 1
                    continue
                copies = COPY_LIST.search(body)
                body = body[: copies.start()] if copies else body
                counts['pages_read_again'] += 1
            for chunk in splitter.split_text(body or ''):
                found = sequences(chunk)
                if len(found) < MIN_WORDS - 2:
                    continue
                key = hash(tuple(words(chunk)))
                prose = is_prose(chunk)
                if len(found & held) / len(found) >= HELD_SHARE:
                    # Held text counts towards both limits below, or each run would add a little more.
                    seen.add(key)
                    tables[path] += not prose
                    counts['chunks_already_held'] += 1
                    continue
                letters = sum(c.isalpha() for c in chunk)
                digits = sum(c.isdigit() for c in chunk)
                if digits > MAX_DIGIT_SHARE * (letters + digits):
                    counts['chunks_skipped_figures'] += 1
                    continue
                if not prose:
                    if ocr:
                        counts['chunks_skipped_unreadable_scan'] += 1
                        continue
                    tables[path] += 1
                    if tables[path] > MAX_TABLE_CHUNKS:
                        counts['chunks_skipped_long_list'] += 1
                        continue
                # Annexures and forms are attached to many circulars, and some files are stored twice.
                if key in seen:
                    counts['chunks_skipped_repeated'] += 1
                    continue
                seen.add(key)
                title = ' '.join((meta.get('title') or '').split())[:TITLE_LENGTH]
                added.append(
                    (
                        f'{title}\n{chunk}' if title else chunk,
                        {
                            **meta,
                            'page_number': page,
                            'page_provenance': 'physical_pdf_page',
                            'total_pages': total,
                            'extraction_method': 'ocr_text' if ocr else 'native_text',
                            'added_by': 'missing_pages',
                        },
                    )
                )
                touched.add(path)
                pages_added.add((path, page))
    counts.update(passages_to_add=len(added), circulars_completed=len(touched), pages_added=len(pages_added))
    return added, dict(counts)


def build(index_dir, output_dir, added, batch=2048):
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    from epfo import config
    from epfo.vector_indexer import encode_normalized, load_faiss_index, save_faiss_index
    from scripts.index_new_circulars import check_index

    index_dir, output_dir = Path(index_dir), Path(output_dir)
    if index_dir.resolve() == output_dir.resolve():
        raise ValueError('Use a separate output directory and check it before publishing')
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    index, texts, metadata = load_faiss_index(str(index_dir))
    if index is None or index.ntotal != len(texts) or len(texts) != len(metadata):
        raise ValueError('The input index is not aligned')
    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=config.EMBEDDING_DEVICE)
    for start in range(0, len(added), batch):
        part = added[start : start + batch]
        vectors = np.asarray(encode_normalized(model, [t for t, _ in part], batch_size=64), dtype='float32')
        if not np.isfinite(vectors).all():
            raise ValueError('Non-finite embeddings')
        first = len(texts)
        if hasattr(index, 'id_map'):
            index.add_with_ids(vectors, np.arange(first, first + len(part), dtype='int64'))
        else:
            index.add(vectors)
        texts.extend(t for t, _ in part)
        metadata.extend(m for _, m in part)
        print(f'Embedded {start + len(part)}/{len(added)}', flush=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    save_faiss_index(index, texts, metadata, str(output_dir))
    return check_index(output_dir, index_dir / 'faiss_index.passages.db')


def main():
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=os.environ.get('OFFLINE_INDEX_ROOT'), help='Folder of the offline index')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--reread', type=Path, help='poor_scans.sqlite written by scripts/reread_poor_scans.py')
    parser.add_argument('--report-only', action='store_true', help='Count what is missing and stop')
    args = parser.parse_args()
    if not args.root:
        parser.error('Set OFFLINE_INDEX_ROOT in .env or pass --root')
    if not args.report_only and not args.output_dir:
        parser.error('--output-dir is required unless --report-only is given')
    offline = Path(args.root) / '_offline_index' / 'circulars.sqlite'
    reread = reread_pages(args.reread) if args.reread else None
    added, report = missing_passages(offline, indexed_circulars(args.index_dir / 'faiss_index.passages.db'), reread)
    if not args.report_only and added:
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            parser.error('Less than 3 GB of free disk space')
        report['passages_before'], report['passages_after'] = build(args.index_dir, args.output_dir, added)
        (args.output_dir / 'missing_pages_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
