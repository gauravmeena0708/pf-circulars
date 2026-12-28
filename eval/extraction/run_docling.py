"""Read the pilot pages with Docling. Runs in Docling's own environment, so it imports nothing from this project.

    <docling venv>/python eval/extraction/run_docling.py --setup default --sample eval/extraction/sample.json \
        --mirror <folder> --out <dir>/default.jsonl --json-dir <dir>/default

Setups:
    default          Docling as installed (RapidOCR, its Chinese and English model)
    replace_broken   default + replace_broken_text_layer; only pages with a text layer can differ
    tesseract_full   full-page Tesseract, eng+hin, 300 dpi
    tesseract_auto   Docling's own choice of regions, with Tesseract eng+hin and replace_broken_text_layer
    rapid_devanagari RapidOCR with its Devanagari model, full page (Hindi documents only)
    easyocr_en_hi    EasyOCR with English and Hindi, full page (reference pages and Hindi documents only: it is slow)
"""

import argparse
import json
import os
import threading
import time
from pathlib import Path

SETUPS = ('default', 'replace_broken', 'tesseract_full', 'tesseract_auto', 'rapid_devanagari', 'easyocr_en_hi')


def build(setup, tesseract, tessdata, threads):
    from docling.datamodel.accelerator_options import AcceleratorOptions
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import (
        EasyOcrOptions,
        OcrAutoOptions,
        OcrMode,
        PdfPipelineOptions,
        RapidOcrOptions,
        TesseractCliOcrOptions,
    )
    from docling.document_converter import DocumentConverter, PdfFormatOption

    options = PdfPipelineOptions()
    options.accelerator_options = AcceleratorOptions(num_threads=threads, device='cpu')
    if setup == 'default':
        options.ocr_options = OcrAutoOptions()
    elif setup == 'replace_broken':
        options.ocr_options = OcrAutoOptions(replace_broken_text_layer=True)
    elif setup == 'easyocr_en_hi':
        options.ocr_options = EasyOcrOptions(lang=['en', 'hi'], use_gpu=False, mode=OcrMode.FULL_PAGE)
    elif setup == 'rapid_devanagari':
        options.ocr_options = RapidOcrOptions(lang=['devanagari'], mode=OcrMode.FULL_PAGE)
    else:
        full = setup == 'tesseract_full'
        options.ocr_options = TesseractCliOcrOptions(
            lang=['eng', 'hin'],
            tesseract_cmd=tesseract,
            path=tessdata,
            scale=300 / 72,
            mode=OcrMode.FULL_PAGE if full else OcrMode.DEFAULT,
            replace_broken_text_layer=not full,
        )
    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)})
    converter.initialize_pipeline(InputFormat.PDF)
    return converter, options


class PeakMemory:
    """Highest resident memory of this process, sampled every half second."""

    def __init__(self):
        import psutil

        self.process, self.peak, self.stopped = psutil.Process(), 0, threading.Event()
        threading.Thread(target=self.watch, daemon=True).start()

    def watch(self):
        while not self.stopped.wait(0.5):
            self.peak = max(self.peak, self.process.memory_info().rss)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--setup', choices=SETUPS, required=True)
    parser.add_argument('--sample', type=Path, required=True)
    parser.add_argument('--mirror', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument(
        '--json-dir', type=Path, help='also keep each page as Docling JSON (layout, boxes, page numbers)'
    )
    parser.add_argument('--tesseract', default=r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    parser.add_argument('--tessdata', default=os.environ.get('TESSDATA_PREFIX'))
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--limit', type=int, help='stop after this many pages')
    args = parser.parse_args(argv)
    from importlib.metadata import version

    memory = PeakMemory()
    start = time.perf_counter()
    converter, options = build(args.setup, args.tesseract, args.tessdata, args.threads)
    loaded = round(time.perf_counter() - start, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.json_dir:
        args.json_dir.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.out.exists():
        done = {(r['path'], r['page']) for r in map(json.loads, args.out.read_text(encoding='utf8').splitlines())}
    references = json.loads(args.sample.with_name('reference.json').read_bytes())
    references = {(r['path'], r['page']) for r in references}
    count = 0
    with args.out.open('a', encoding='utf8') as out:
        for doc in json.loads(args.sample.read_bytes())['documents']:
            if args.setup == 'rapid_devanagari' and doc['lang'] != 'hi':
                continue
            for page in doc['pages']:
                if args.setup == 'easyocr_en_hi' and doc['lang'] != 'hi' and (doc['path'], page) not in references:
                    continue
                if (doc['path'], page) in done or (args.limit and count >= args.limit):
                    continue
                count += 1
                row = {'setup': args.setup, 'path': doc['path'], 'page': page}
                start = time.perf_counter()
                try:
                    result = converter.convert(args.mirror / doc['path'], page_range=(page, page))
                    document = result.document
                    row['text'] = document.export_to_markdown()
                    row['status'] = result.status.value
                    row['tables'] = len(document.tables)
                    row['headings'] = sum(t.label.value in ('section_header', 'title') for t in document.texts)
                    scores = result.confidence.pages.get(page)
                    row['scores'] = {
                        k: round(v, 3)
                        for k in ('parse_score', 'layout_score', 'ocr_score')
                        if scores is not None and (v := getattr(scores, k, None)) is not None and v == v
                    }
                    if args.json_dir:
                        body = json.dumps(document.export_to_dict(), ensure_ascii=False)
                        row['json_bytes'] = len(body.encode())
                        (args.json_dir / f'{doc["doc_id"]}-p{page}.json').write_text(body, encoding='utf8')
                except Exception as error:
                    row['error'] = repr(error)[:300]
                row['seconds'] = round(time.perf_counter() - start, 2)
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
                out.flush()
    memory.stopped.set()
    info = {
        'setup': args.setup,
        'pages_this_run': count,
        'load_seconds': loaded,
        'peak_rss_mb': round(memory.peak / 2**20),
        'threads': args.threads,
        'versions': {p: version(p) for p in ('docling', 'docling-core', 'docling-parse', 'rapidocr', 'torch')},
        'options': json.loads(options.model_dump_json()),
    }
    args.out.with_suffix('.info.json').write_text(json.dumps(info, indent=1) + '\n', encoding='utf8')
    print(args.setup, count, 'pages; peak', info['peak_rss_mb'], 'MB; load', loaded, 's')


if __name__ == '__main__':
    main()
