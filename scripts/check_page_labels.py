"""Do the page numbers of indexed passages point to the right PDF page? Reads only; changes nothing.

    python -m scripts.check_page_labels --size 60 --out <file.json>

Takes the same number of passages from each origin (first import, missing pages, statutes ...). For a labelled passage
it looks for the passage's words on every page of the local PDF: the label is right when no other page fits clearly
better. ``pdf_text`` counts the labels checked against the PDF's own text layer, which is independent of the index;
the others are checked against the stored OCR of the page. For a passage without a page it counts how often one page
fits clearly, which is what scripts/backfill_pages.py needs.
"""

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.audit_corpus import INDEX as OFFLINE
from scripts.audit_corpus import read_only
from scripts.backfill_pages import MIN_MARGIN, MIN_SCORE, MIN_WORDS, match_page, words


def judge(text, label, pages):
    """'right', 'wrong', 'unclear' or 'too_short' for a labelled passage. ``pages``: {number: page text}."""
    wanted = Counter(words(text))
    total = sum(wanted.values())
    if total < MIN_WORDS:
        return 'too_short'
    share = {n: sum((wanted & Counter(words(body))).values()) / total for n, body in pages.items()}
    best = max(share.values(), default=0)
    if share.get(label, 0) >= MIN_SCORE and best - share[label] < MIN_MARGIN:
        return 'right'
    return 'wrong' if best >= MIN_SCORE and best - share.get(label, 0) >= MIN_MARGIN else 'unclear'


def local_file(metadata, by_path, by_name):
    """The offline copy of a passage's source, by year folder and name, or by a name that is used only once."""
    link = metadata.get('source_pdf') or metadata.get('english_pdf_link') or ''
    match = re.search(r'/Circulars/([^/]+/[^/?#]+)$', unquote(urlsplit(link).path))
    if match and 'Circulars/' + match[1] in by_path:
        return 'Circulars/' + match[1]
    same = by_name.get((metadata.get('source_pdf_original_filename') or '').casefold(), [])
    return same[0] if len(same) == 1 else None


def main(argv=None):
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--size', type=int, default=60, help='passages for each origin')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--mirror', default=os.environ.get('OFFLINE_INDEX_ROOT'))
    args = parser.parse_args(argv)
    import pymupdf

    mirror = Path(args.mirror.strip('\'"'))
    offline = read_only(mirror / OFFLINE)
    by_path = {p: i for i, p in offline.execute('select id, rel_path from documents')}
    by_name = defaultdict(list)
    for path in by_path:
        by_name[path.rsplit('/', 1)[-1].casefold()].append(path)
    passages = defaultdict(list)
    for number, meta in read_only(args.index_dir / 'faiss_index.passages.db').execute(
        'select id, metadata from passages'
    ):
        meta = json.loads(meta)
        labelled = meta.get('page_provenance') == 'physical_pdf_page'
        passages[(meta.get('added_by') or 'first_import', labelled)].append((number, meta))
    db = read_only(args.index_dir / 'faiss_index.passages.db')
    rng = random.Random(args.seed)
    results = {}
    for (origin, labelled), rows in sorted(passages.items()):
        counts, wrong = Counter(), []
        for number, meta in rng.sample(rows, min(args.size, len(rows))):
            path = local_file(meta, by_path, by_name)
            if path is None:
                counts['no_local_copy'] += 1
                continue
            text = db.execute('select text from passages where id = ?', (number,)).fetchone()[0]
            title = meta.get('title') or ''
            text = text.removeprefix(title)  # added as the first line; it is not on the page
            pages = dict(
                offline.execute(
                    'select cast(c3 as integer), c0 from pages_content where cast(c2 as integer) = ?', (by_path[path],)
                )
            )
            if not labelled:
                rows_ = [{'page': n, 'method': '', 'counts': Counter(words(b))} for n, b in sorted(pages.items())]
                found = match_page(text, rows_) if rows_ else None
                counts['one_page_fits' if found else 'unclear'] += 1
                continue
            label = int(meta['page_number'])
            source = 'stored_text'
            with pymupdf.open(mirror / path) as pdf:
                if label > len(pdf):
                    counts['beyond_the_last_page'] += 1
                    wrong.append([number, path, label])
                    continue
                body = pdf[label - 1].get_text()
                if len(body) >= 80:
                    pages[label], source = body, 'pdf_text'
            verdict = judge(text, label, pages)
            counts[f'{source}:{verdict}'] += 1
            if verdict == 'wrong':
                wrong.append([number, path, label])
        name = f'{origin}|{"labelled" if labelled else "no_page"}'
        results[name] = {'passages': len(rows), **counts, 'wrong_examples': wrong[:5]}
        print(name, dict(results[name]), flush=True)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n')


if __name__ == '__main__':
    main()
