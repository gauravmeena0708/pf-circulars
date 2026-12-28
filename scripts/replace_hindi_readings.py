"""Replace the search passages that came from the first, damaged reading of Hindi scans.

    python scripts/reread_poor_scans.py --hindi
    python scripts/replace_hindi_readings.py --report-only
    python scripts/replace_hindi_readings.py --output-dir <folder outside the repo>

The offline index first read Hindi files with Tesseract's languages in the order hin+eng, which drops
digits from dates and numbers. This finds the passages whose text is in such a reading of the page they
name, and makes them again from the second reading. A page keeps its old passages when the second reading
is poor or has clearly fewer words. All other passages keep their text, metadata and vector; those
after a replaced one move to a lower id, and the new ones are at the end.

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
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.add_missing_pages import MIN_OCR_CONFIDENCE, MIN_REREAD_WORDS, site_path, words  # noqa: E402
from scripts.index_hindi_circulars import _name, passages  # noqa: E402

LINKS = ('source_pdf', 'hindi_pdf_link', 'english_pdf_link')
ADDED_BY = ('hindi_circulars', 'missing_pages')
MIN_WORDS_KEPT = 0.8  # share of the first reading's words that the second must have


def squeeze(text):
    return re.sub(r'\W+', '', text)


def word_count(text):
    """Hindi and English words together: smudges on an English page were first read as Hindi."""
    return len(re.findall('[\u0900-\u097f]{2,}|[A-Za-z]{3,}', text))


def _read(path):
    return closing(sqlite3.connect(f'file:{Path(path).as_posix()}?mode=ro', uri=True))


def first_readings(offline_db):
    """{(lower-case path, page): text} of the pages read as hin+eng."""
    with _read(offline_db) as db:
        paths = dict(db.execute('select id, rel_path from documents'))
        return {
            (paths[number].casefold(), page): body or ''
            for number, page, body in db.execute(
                "select cast(doc_id as integer), cast(page_no as integer), body from pages where method = 'ocr_hin_eng'"
            )
            if number in paths
        }


def second_readings(reread_db):
    """{(lower-case path, page): (text, confidence, words)}"""
    with _read(reread_db) as db:
        rows = db.execute('select rel_path, page_no, text, conf, words from pages where error is null')
        return {(path.casefold(), page): (text, conf, count) for path, page, text, conf, count in rows}


def affected(texts, metadata, first):
    """{(path, page): [passage id]} of the passages whose text is in the first reading of the page they name."""
    by_name = defaultdict(set)
    for path, _ in first:
        by_name[_name(path)].add(path)
    squeezed, found = {}, defaultdict(list)
    for number, (text, meta) in enumerate(zip(texts, metadata)):
        if meta.get('added_by') not in ADDED_BY:
            continue
        links = [meta[field] for field in LINKS if meta.get(field)]
        paths = [site_path(link) for link in links]
        # Listed under a folder that the mirror does not have: a file name found once is that circular.
        paths += [next(iter(by_name[_name(link)])) for link in links if len(by_name[_name(link)]) == 1]
        chunk = squeeze(text.partition('\n')[2] or text)
        for path in dict.fromkeys(paths):
            key = (path, meta.get('page_number'))
            if key not in first:
                continue
            if key not in squeezed:
                squeezed[key] = squeeze(first[key])
            if chunk in squeezed[key]:
                found[key].append(number)
                break
    return found


def plan(texts, metadata, first, second):
    """(ids to remove, [(text, metadata)] to add, counts)"""
    found = affected(texts, metadata, first)
    report, usable = Counter(pages_affected=len(found)), {}
    for key, numbers in found.items():
        report['passages_affected'] += len(numbers)
        if key not in second:
            report['pages_kept_not_read_again'] += 1
        elif second[key][1] < MIN_OCR_CONFIDENCE or second[key][2] < MIN_REREAD_WORDS:
            report['pages_kept_poor_second_reading'] += 1
        elif word_count(second[key][0]) < MIN_WORDS_KEPT * word_count(first[key]):
            report['pages_kept_fewer_words'] += 1
        else:
            usable[key] = numbers
    replaced = {number for numbers in usable.values() for number in numbers}
    held = {hash(tuple(words(text))) for number, text in enumerate(texts) if number not in replaced}
    removed, added = set(), []
    for key, numbers in usable.items():
        old = metadata[numbers[0]]
        new, counts = passages(
            old, old.get('source_pdf') or '', old.get('total_pages'), [(key[1], second[key][0], 'ocr_text')], held
        )
        if not new:
            report['pages_kept_no_passage_from_second_reading'] += 1
            # Their text stays, so a later page must not add it again.
            held.update(hash(tuple(words(texts[number]))) for number in numbers)
            continue
        report.update(counts)
        report['pages_replaced'] += 1
        removed.update(numbers)
        added += [(text, dict(old)) for text, _ in new]
    report.update(passages_removed=len(removed), passages_added=len(added))
    return removed, added, dict(report)


def build(index_dir, output_dir, texts, metadata, removed, added, encode):
    """Write the new index files. ``encode`` turns texts into unit vectors."""
    import faiss
    import numpy as np

    from epfo.vector_indexer import load_faiss_binary_index, save_faiss_index

    index_dir, output_dir = Path(index_dir), Path(output_dir)
    if index_dir.resolve() == output_dir.resolve():
        raise ValueError('Use a separate output directory and check it before publishing')
    index = load_faiss_binary_index(str(index_dir), None)
    if index is None or index.ntotal != len(texts):
        raise ValueError('The input index is not aligned')
    ids = faiss.vector_to_array(index.id_map)
    if not np.array_equal(ids, np.arange(len(texts))):
        raise ValueError('The vectors are not in passage order')
    old = faiss.downcast_index(index.index).reconstruct_n(0, index.ntotal)
    kept = np.array([n for n in range(len(texts)) if n not in removed], dtype='int64')
    new = np.asarray(encode([text for text, _ in added]), dtype='float32').reshape(len(added), old.shape[1])
    if not np.isfinite(new).all():
        raise ValueError('Non-finite embeddings')
    vectors = np.concatenate([old[kept], new])
    result = faiss.IndexIDMap(faiss.IndexFlatIP(old.shape[1]))
    result.add_with_ids(vectors, np.arange(len(vectors), dtype='int64'))
    output_dir.mkdir(parents=True, exist_ok=True)
    save_faiss_index(
        result,
        [texts[n] for n in kept] + [text for text, _ in added],
        [metadata[n] for n in kept] + [meta for _, meta in added],
        str(output_dir),
    )
    return check(index_dir, output_dir, kept, len(added))


def check(index_dir, output_dir, kept, added):
    """Raise unless the saved files are aligned and every kept passage has its text, metadata and vector."""
    import gzip

    import faiss
    import numpy as np

    from epfo.vector_indexer import load_faiss_binary_index

    rows, vectors = [], []
    for folder in (index_dir, output_dir):
        with _read(folder / 'faiss_index.passages.db') as db:
            rows.append(db.execute('select text, metadata from passages order by id').fetchall())
        index = load_faiss_binary_index(str(folder), None)
        vectors.append(faiss.downcast_index(index.index).reconstruct_n(0, index.ntotal))
    if [(t, json.loads(m)) for t, m in rows[1][: len(kept)]] != [
        (rows[0][n][0], json.loads(rows[0][n][1])) for n in kept
    ]:
        raise ValueError('A passage that should have been kept was changed')
    if not np.array_equal(vectors[1][: len(kept)], vectors[0][kept]):
        raise ValueError('A vector that should have been kept was changed')
    with gzip.open(output_dir / 'faiss_index.bm25.json.gz', 'rt', encoding='utf-8') as source:
        sparse = json.load(source)['document_count']
    if not len(rows[1]) == len(vectors[1]) == sparse == len(kept) + added:
        raise ValueError(f'{len(rows[1])} passages, {len(vectors[1])} vectors, {sparse} in the BM25 cache')
    return len(rows[0]), len(rows[1])


def main():
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', default=os.environ.get('OFFLINE_INDEX_ROOT'), help='Folder of the offline index')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--report-only', action='store_true', help='Count what would change and stop')
    args = parser.parse_args()
    if not args.root:
        parser.error('Set OFFLINE_INDEX_ROOT in .env or pass --root')
    if not args.report_only and not args.output_dir:
        parser.error('--output-dir is required unless --report-only is given')
    folder = Path(args.root) / '_offline_index'
    with _read(args.index_dir / 'faiss_index.passages.db') as db:
        rows = db.execute('select text, metadata from passages order by id').fetchall()
    texts, metadata = [text for text, _ in rows], [json.loads(raw) for _, raw in rows]
    first = first_readings(folder / 'circulars.sqlite')
    removed, added, report = plan(texts, metadata, first, second_readings(folder / 'reread/hindi_scans.sqlite'))
    if not args.report_only and added:
        if report.get('pages_kept_not_read_again'):
            parser.error('Some affected pages were not read again: run reread_poor_scans.py --hindi first')
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            parser.error('Less than 3 GB of free disk space')
        import torch
        from sentence_transformers import SentenceTransformer

        from epfo import config
        from epfo.vector_indexer import encode_normalized

        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=config.EMBEDDING_DEVICE)
        report['passages_before'], report['passages_after'] = build(
            args.index_dir,
            args.output_dir,
            texts,
            metadata,
            removed,
            added,
            lambda part: encode_normalized(model, part, batch_size=64),
        )
        (args.output_dir / 'hindi_readings_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
