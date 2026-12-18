"""Add the Code on Social Security 2020, its 2026 Rules and Schemes, and their amendments to the index.

    python scripts/index_statutes.py --pdf-dir <folder> --report-only
    python scripts/index_statutes.py --pdf-dir <folder> --output-dir <folder outside the repo>

Each source below names its official address and SHA-256. A PDF is read from --pdf-dir when a
file there has that hash; otherwise it is downloaded and kept only if the hash matches.

The Gazette prints each instrument twice, in Hindi and then in English. English pages are indexed
from the PDF's own text. The Hindi text layer of these PDFs is unreliable (the font maps letters
wrongly), so Hindi pages are read with Tesseract instead and marked as such: OCR can misread
numbers, so the English page is the one to quote. Passages carry the physical page number.
Sources already in the index are skipped, so a second run adds nothing.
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

from scripts.add_missing_pages import CHUNK_OVERLAP, CHUNK_SIZE, build, is_prose, words  # noqa: E402

EGAZETTE = 'https://egazette.gov.in/WriteReadData/2026/'
SOURCES = [
    {
        'file': 'code_on_social_security_2020.pdf',
        'url': 'https://www.indiacode.nic.in/bitstream/123456789/16823/1/aA2020-36.pdf',
        'sha256': '53ad67f75fbc874fd837274e9e887fac7a21cc55c7454398b2cdb96046fd7967',
        'title': 'The Code on Social Security, 2020 (Act 36 of 2020), India Code text as on 21.11.2025',
        'short': 'Code on Social Security 2020',
        'number': 'Act No. 36 of 2020',
        'date': '28/09/2020',
    },
    {
        'file': 'ss_central_rules_2026_gsr344.pdf',
        'url': EGAZETTE + '272366.pdf',
        'sha256': '3b8cd59a72eb79268ce32689fe04383938cbdfe38bb829ed567179110833bcf0',
        'title': 'The Social Security (Central) Rules, 2026',
        'short': 'Social Security (Central) Rules 2026',
        'number': 'G.S.R. 344(E)',
        'date': '08/05/2026',
    },
    {
        'file': 'epf_scheme_2026_gsr525_gazette.pdf',
        'url': EGAZETTE + '273957.pdf',
        'sha256': '4e062db5bf5d8b904ae1c0d4af10950dc01de7df8360398dfe197d6d06aef489',
        'title': "Employees' Provident Funds Scheme, 2026",
        'short': 'EPF Scheme 2026',
        'number': 'G.S.R. 525(E)',
        'date': '29/06/2026',
    },
    {
        'file': 'eps_scheme_2026_gsr527_gazette.pdf',
        'url': EGAZETTE + '273951.pdf',
        'sha256': '6bd9d6fb82a1e0e6efcc6dff3901485aaf101dd621a68b8592409585e18a6592',
        'title': "Employees' Pension Scheme, 2026",
        'short': 'EPS 2026',
        'number': 'G.S.R. 527(E)',
        'date': '29/06/2026',
    },
    {
        'file': 'edli_scheme_2026_gsr526_gazette.pdf',
        'url': EGAZETTE + '273942.pdf',
        'sha256': 'a4a61bcf182dcaab026ad49ab50044d088f91930b9967494ac559054daecc957',
        'title': "Employees' Deposit-Linked Insurance Scheme, 2026",
        'short': 'EDLI Scheme 2026',
        'number': 'G.S.R. 526(E)',
        'date': '29/06/2026',
    },
    {
        'file': 'epf_corrigenda_gsr703_04082026.pdf',
        'url': EGAZETTE + '275186.pdf',
        'sha256': '053c7ce5bf50809737dea4820ce7ad0cfcdf4ebf500e06b4b2c06dea691bc428',
        'title': "Corrigenda to the Employees' Provident Funds Scheme, 2026",
        'short': 'EPF Scheme 2026 corrigenda',
        'number': 'G.S.R. 703(E)',
        'date': '04/08/2026',
    },
    {
        'file': 'eps_corrigenda_gsr704_04082026.pdf',
        'url': EGAZETTE + '275187.pdf',
        'sha256': '642aded84463e48119fea7bf846dfe30d77233f0623bbe99f2239f32d066a7fc',
        'title': "Corrigenda to the Employees' Pension Scheme, 2026",
        'short': 'EPS 2026 corrigenda',
        'number': 'G.S.R. 704(E)',
        'date': '04/08/2026',
    },
    {
        'file': 'edli_corrigenda_gsr705_04082026.pdf',
        'url': EGAZETTE + '275188.pdf',
        'sha256': '8e739f4b6aa49e5de351dbcd79c47df9e9ff84daab56cc4c524286ad9bf508b0',
        'title': "Corrigenda to the Employees' Deposit-Linked Insurance Scheme, 2026",
        'short': 'EDLI Scheme 2026 corrigenda',
        'number': 'G.S.R. 705(E)',
        'date': '04/08/2026',
    },
    {
        'file': 'wage_ceiling_17092026.pdf',
        'url': EGAZETTE + '276299.pdf',
        'sha256': '970c2ea088c808a2427f630ba344ab8cfc7a26a10ba9babee2f150b0451c70df',
        'title': 'Wage ceiling of Rs 25,000 for Chapter III of the Code on Social Security, 2020',
        'short': 'Wage ceiling notification 2026',
        'number': 'S.O. 5109(E)',
        'date': '17/09/2026',
    },
    {
        'file': 'eps_amend_gsr847_25092026.pdf',
        'url': EGAZETTE + '276595.pdf',
        'sha256': '86fd628ab0c61f22f9e801138c51a107d8a4d4618d2c077c6234e9c5a10eb22f',
        'title': "Employees' Pension (Amendment) Scheme, 2026: paragraph 7(1)(iii)",
        'short': 'EPS 2026 amendment (G.S.R. 847(E))',
        'number': 'G.S.R. 847(E)',
        'date': '25/09/2026',
    },
    {
        'file': 'eps_amend_gsr890_15102026.pdf',
        'url': EGAZETTE + '277193.pdf',
        'sha256': '836fddb3bc4b54657ea26c847c9fc061e19b4f6f0d8097b3a68f3751c10528dc',
        'title': "Employees' Pension (Amendment) Scheme, 2026: paragraph 4(2)",
        'short': 'EPS 2026 amendment (G.S.R. 890(E))',
        'number': 'G.S.R. 890(E)',
        'date': '15/10/2026',
    },
]
MIN_PAGE_CHARACTERS = 40
MIN_WORDS = 10
OCR_DPI = 300
# Gazette pages end with the printer's line and the digital signature block.
BOILERPLATE = re.compile(
    r'^.*(?:Uploaded by Dte\. of Printing|Published by the Controller of Publications|Digitally signed by|'
    r'^Date: \d{4}\.\d\d\.\d\d|^\+05\'30\'|xxxGID[A-Z]xxx).*$',
    re.M,
)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fetch(source, pdf_dir):
    """Path of a local copy with the recorded hash, downloading it into pdf_dir if needed."""
    path = Path(pdf_dir) / source['file']
    if path.exists() and sha256(path) == source['sha256']:
        return path
    import requests

    response = requests.get(source['url'], timeout=180, headers={'User-Agent': 'Mozilla/5.0'})
    response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest() != source['sha256']:
        raise ValueError(f'{source["url"]} does not match the recorded SHA-256')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(response.content)
    return path


def is_hindi(text):
    hindi = len(re.findall('[\u0900-\u097f]', text))
    latin = len(re.findall('[A-Za-z]', text))
    return hindi > latin


def ocr_hindi(images, workers):
    import pytesseract
    from PIL import Image

    from epfo.tesseract import configure

    configure()

    def read(png):
        return pytesseract.image_to_string(Image.open(io.BytesIO(png)), lang='hin+eng')

    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(read, images))


def page_texts(path, workers=4):
    """[(page number, text, method)] for every page with text, Hindi pages read by Tesseract."""
    import pymupdf

    pages, hindi = [], []
    with pymupdf.open(path) as document:
        for number, page in enumerate(document, start=1):
            text = page.get_text()
            if is_hindi(text):
                hindi.append((number, page.get_pixmap(dpi=OCR_DPI).tobytes('png')))
            else:
                pages.append((number, text, 'native_text'))
    for (number, _), text in zip(hindi, ocr_hindi([png for _, png in hindi], workers)):
        pages.append((number, text, 'ocr_text'))
    return sorted(pages)


def passages(source, pages):
    """[(text, metadata)] for one source, and the counts behind them."""
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    counts, added = Counter(), []
    total = max((number for number, _, _ in pages), default=0)
    for number, text, method in pages:
        text = BOILERPLATE.sub('', text).strip()
        if len(text) < MIN_PAGE_CHARACTERS:
            counts['pages_without_text'] += 1
            continue
        language = 'hi' if is_hindi(text) else 'en'
        counts[f'pages_{language}'] += 1
        for chunk in splitter.split_text(text):
            if len(words(chunk)) < MIN_WORDS:
                counts['chunks_too_short'] += 1
                continue
            if method == 'ocr_text' and not is_prose(chunk):
                counts['chunks_skipped_unreadable_ocr'] += 1
                continue
            label = source['short'] + (' (Hindi, OCR)' if language == 'hi' else '')
            added.append(
                (
                    f'{label}\n{chunk}',
                    {
                        'source_pdf': f'statutes/{source["file"]}',
                        'source_pdf_original_filename': source['file'],
                        'page_number': number,
                        'page_provenance': 'physical_pdf_page',
                        'total_pages': total,
                        'serial_no': 'STATUTE',
                        'title': source['title'],
                        'circular_no': source['number'],
                        'date': source['date'],
                        'english_pdf_link': source['url'],
                        'source_url': source['url'],
                        'hindi_pdf_link': None,
                        'doc_type': 'statute',
                        'language': language,
                        'extraction_method': method,
                        'sha256': source['sha256'],
                        'added_by': 'statutes',
                    },
                )
            )
    counts['passages'] = len(added)
    return added, counts


def indexed_sources(passages_db):
    with sqlite3.connect(f'file:{Path(passages_db).as_posix()}?mode=ro', uri=True) as db:
        rows = db.execute("select distinct json_extract(metadata, '$.source_pdf') from passages")
        return {row[0] for row in rows}


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--pdf-dir', type=Path, required=True, help='Folder holding (or to receive) the PDFs')
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) // 2), help='Tesseract runs')
    parser.add_argument('--report-only', action='store_true', help='Read the PDFs, count passages and stop')
    args = parser.parse_args()
    if not args.report_only and not args.output_dir:
        parser.error('--output-dir is required unless --report-only is given')
    held = indexed_sources(args.index_dir / 'faiss_index.passages.db')
    added, report = [], {}
    for source in SOURCES:
        if f'statutes/{source["file"]}' in held:
            report[source['file']] = 'already indexed'
            continue
        found, counts = passages(source, page_texts(fetch(source, args.pdf_dir), args.workers))
        added += found
        report[source['file']] = dict(counts)
        print(source['file'], dict(counts), flush=True)
    report['passages_to_add'] = len(added)
    if not args.report_only and added:
        if shutil.disk_usage(ROOT).free < 3 * 1024**3:
            parser.error('Less than 3 GB of free disk space')
        report['passages_before'], report['passages_after'] = build(args.index_dir, args.output_dir, added)
        (args.output_dir / 'statutes_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    return 0


if __name__ == '__main__':
    sys.exit(main())
