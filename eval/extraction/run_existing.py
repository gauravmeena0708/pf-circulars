"""Read the pilot pages with the project's own functions (setup A).

    python -m eval.extraction.run_existing --sample eval/extraction/sample.json --out <dir>/existing.jsonl

``existing`` follows epfo.offline_index: the text layer when it has 80 characters, otherwise Tesseract at 300 dpi
in the document's language; thin text over a scan keeps the longer reading. The letterhead is left in, since the other
setups keep it. ``--reread`` uses scripts.reread_poor_scans (English and Hindi, rotation, background removal).
"""

import argparse
import json
import os
import time
from pathlib import Path


def read_existing(path, page_no, lang):
    import pymupdf

    from epfo import offline_index as oi

    with pymupdf.open(path) as document:
        page = document[page_no - 1]
        text = oi.tidy(page.get_text())
        scan = oi.image_coverage(page) > oi.IMAGE_COVER
    if len(text) >= oi.MIN_TEXT_LAYER and not (len(text) < oi.THIN_TEXT and scan):
        return text, 'text'
    ocr, _ = oi.ocr_page(path, page_no, 'hin+eng' if lang == 'hi' else 'eng')
    return (ocr, 'ocr') if len(ocr) > len(text) or len(text) < oi.MIN_TEXT_LAYER else (text, 'text')


def read_again(path, page_no, lang):
    from scripts.reread_poor_scans import best_reading, page_image

    (text, _, _), rotation = best_reading(page_image(path, page_no))
    return text, f'ocr rotation {rotation}'


def main(argv=None):
    from dotenv import load_dotenv

    from epfo import offline_index as oi

    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reread', action='store_true')
    parser.add_argument('--tessdata', type=Path, help='folder with eng, hin and osd data')
    parser.add_argument('--mirror', default=os.environ.get('OFFLINE_INDEX_ROOT'))
    args = parser.parse_args(argv)
    oi.configure_tesseract(args.tessdata)
    mirror = Path(args.mirror.strip('\'"'))
    read = read_again if args.reread else read_existing
    name = 'reread' if args.reread else 'existing'
    args.out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        rows = map(json.loads, args.out.read_text(encoding='utf8').splitlines())
        done = {(r['path'], r['page']) for r in rows}
    with args.out.open('a', encoding='utf8') as out:
        for doc in json.loads(args.sample.read_bytes())['documents']:
            for page in doc['pages']:
                if (doc['path'], page) in done:
                    continue
                row = {'setup': name, 'path': doc['path'], 'page': page}
                start = time.perf_counter()
                try:
                    row['text'], row['method'] = read(mirror / doc['path'], page, doc['lang'])
                except Exception as error:
                    row['error'] = repr(error)[:300]
                row['seconds'] = round(time.perf_counter() - start, 2)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()


if __name__ == '__main__':
    main()
