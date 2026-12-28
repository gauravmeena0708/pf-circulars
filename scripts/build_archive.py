"""Build the GitHub Pages site from the shared catalogue and OCR records."""

import hashlib
import html
import json
import os
import re
import shutil
import unicodedata
from collections import defaultdict
from contextlib import chdir
from datetime import datetime
from pathlib import Path

from epfo.official_links import official_url
from epfo.policy_registry import registered_policies
from scripts.archive_topics import run_classification
from scripts.build_division_register import build as build_division_register
from scripts.build_framework import build as build_framework
from scripts.build_policy_catalogue import build as build_policy_catalogue
from scripts.build_policy_catalogue import extend_partial_readings
from scripts.manual_changes import build as build_manual_changes

ROOT = Path(__file__).resolve().parents[1]
SEARCH_INDEX_VERSION = 2


def load_json_file(path):
    return json.loads(Path(path).read_bytes()) if Path(path).exists() else {}


def save_compact_json_file(data, path):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf8')


def tokenize_for_search(value):
    """Returns normalized Unicode word tokens shared by the static search index."""
    normalized = unicodedata.normalize('NFKC', html.unescape(str(value or ''))).casefold()
    tokens = []
    current = []

    for character in normalized:
        if unicodedata.category(character)[0] in {'L', 'M', 'N'}:
            current.append(character)
        elif current:
            token = ''.join(current)
            if len(token) >= 2:
                tokens.append(token)
            current = []

    if current:
        token = ''.join(current)
        if len(token) >= 2:
            tokens.append(token)

    return tokens


def posting_bucket(token):
    """Maps a token to a safe, cacheable GitHub Pages filename bucket."""
    first = token[0] if token else ''
    return first if first in 'abcdefghijklmnopqrstuvwxyz0123456789' else 'other'


def circular_dedupe_key(circular):
    """
    Returns a stable identity key for a circular so the same underlying PDF
    scraped into two year buckets (e.g. a dated financial year and the
    'Old Circulars' fallback bucket) is only indexed once. Includes the PDF
    basename because EPFO issues batches of genuinely distinct circulars
    sharing one file number and date (e.g. one flood-relief circular number
    sent as 9 different zonal-office PDFs on the same day) — (circular_no,
    date) alone is not a safe identity key; only an identical file should
    collapse two rows.
    """
    circular_no = re.sub(r'\s+', ' ', (circular.get('circular_no') or '').strip().lower())
    date = (circular.get('date') or '').strip()
    url = circular.get('english_pdf_link') or circular.get('hindi_pdf_link') or ''
    basename = url if '/wp-content/' in url else url.rsplit('/', 1)[-1].lower()
    if circular_no:
        return (circular_no, date, basename)
    title = re.sub(r'\s+', ' ', (circular.get('title') or '').strip().lower())
    return (title, date, basename)


def build_static_search_index():
    """
    Builds the compact, all-years search assets used by the GitHub Pages UI.

    The catalog contains only display metadata. Full OCR text stays in the
    existing year files, while token-to-document postings are split by first
    character so ordinary searches download only the buckets they need.
    """
    metadata = load_json_file('data/metadata.json') or {}
    years = metadata.get('years', [])
    if not years:
        print("No metadata found. Run fetch first.")
        return

    documents = []
    postings = defaultdict(list)
    reading_links = {}
    incomplete = []
    documents_with_text = 0
    seen_keys = {}
    duplicates = []

    for year in years:
        circulars = load_json_file(f'data/circulars-{year}.json') or []
        indexed_data = load_json_file(f'data/index-{year}.json') or {}

        for circular in circulars:
            dedupe_key = circular_dedupe_key(circular)
            if dedupe_key in seen_keys:
                duplicates.append(
                    {
                        'title': circular.get('title'),
                        'circular_no': circular.get('circular_no'),
                        'kept_year': seen_keys[dedupe_key],
                        'dropped_year': year,
                        'dropped_url': circular.get('english_pdf_link') or circular.get('hindi_pdf_link'),
                    }
                )
                continue
            seen_keys[dedupe_key] = year

            english_link = circular.get('english_pdf_link')
            hindi_link = circular.get('hindi_pdf_link')
            ocr_link = None
            if english_link and english_link in indexed_data:
                ocr_link = english_link
            elif hindi_link and hindi_link in indexed_data:
                ocr_link = hindi_link

            ocr_record = indexed_data.get(ocr_link, {}) if ocr_link else {}
            ocr_content = ocr_record.get('ocr_content', '') or ''
            if not ocr_content.strip() or ocr_content.startswith('OCR_ERROR:') or ocr_record.get('method') == 'failed':
                ocr_content = ''
                ocr_link = None
            # Guard the comparisons: without this, a missing OCR link and a
            # missing English link compare equal (None == None) and incorrectly
            # mark the document as having an English reproduction.
            ocr_source = (
                1 if ocr_link and ocr_link == english_link else (2 if ocr_link and ocr_link == hindi_link else 0)
            )

            if ocr_link:
                reading_links[ocr_link] = ocr_link
                reading_links.setdefault(official_url(ocr_link), ocr_link)
            indexed = int(ocr_record.get('pages_indexed') or 0)
            total = int(ocr_record.get('total_pages') or 0)
            partial = indexed < total
            if partial:
                incomplete.append(
                    dict(url=ocr_link or english_link or hindi_link, pages_indexed=indexed, total_pages=total)
                )
            document_id = len(documents)
            documents.append(
                [
                    circular.get('serial_no'),
                    circular.get('title'),
                    circular.get('circular_no'),
                    circular.get('date'),
                    hindi_link,
                    english_link,
                    year,
                    ocr_source,
                    circular.get('division') or 'Head Office',
                    circular.get('sub_division') or '',
                    circular.get('doc_type') or 'Circular',
                    circular.get('addl_link') or None,
                    circular.get('addl_link_title') or None,
                    partial,
                ]
            )

            searchable_parts = [
                circular.get('title'),
                circular.get('circular_no'),
                circular.get('date'),
                circular.get('division') or 'Head Office',
                circular.get('doc_type') or 'Circular',
                ocr_content,
            ]
            document_tokens = set()
            for part in searchable_parts:
                document_tokens.update(tokenize_for_search(part))

            for token in sorted(document_tokens):
                postings[token].append(document_id)

            if ocr_link:
                documents_with_text += 1

    output_directory = os.path.join('data', 'search')
    os.makedirs(output_directory, exist_ok=True)

    save_compact_json_file(reading_links, 'data/search/reading-links.json')
    save_compact_json_file(incomplete, 'data/search/incomplete.json')
    print(f'{len(incomplete)} incomplete readings. Details in data/search/incomplete.json')
    bucket_contents = defaultdict(dict)
    for token in sorted(postings):
        bucket_contents[posting_bucket(token)][token] = postings[token]

    buckets = sorted(bucket_contents)
    digest = hashlib.sha256(json.dumps(documents, ensure_ascii=False).encode('utf-8'))
    for token in sorted(postings):
        digest.update(json.dumps([token, postings[token]], ensure_ascii=False).encode('utf-8'))
    build_id = digest.hexdigest()
    manifest = {
        'version': SEARCH_INDEX_VERSION,
        'build_id': build_id,
        'years': years,
        'document_count': len(documents),
        'documents_with_text': documents_with_text,
        'buckets': buckets,
    }
    catalog = {
        'version': SEARCH_INDEX_VERSION,
        'build_id': build_id,
        'documents': documents,
    }

    save_compact_json_file(catalog, os.path.join(output_directory, 'catalog.json'))
    for bucket in buckets:
        save_compact_json_file(
            bucket_contents[bucket],
            os.path.join(output_directory, f'postings-{bucket}.json'),
        )

    if duplicates:
        save_compact_json_file(duplicates, os.path.join(output_directory, 'duplicates.json'))
        print(f"Removed {len(duplicates)} duplicate circular(s) also listed under another year bucket.")

    print(
        f"Built static search index for {len(documents)} documents "
        f"({documents_with_text} with reproduced text, {len(buckets)} buckets)."
    )

    run_classification()
    save_compact_json_file(manifest, os.path.join(output_directory, 'manifest.json'))


def year_for(record):
    if record.get('financial_year'):
        return record['financial_year']
    try:
        date = datetime.strptime(record['date'], '%d/%m/%Y')
    except (ValueError, TypeError, KeyError):
        return 'Unknown'
    start = date.year - int(date.month < 4)
    return f'{start}-{start + 1}'


def archive_texts():
    texts = {}
    for folder in (ROOT / 'archive/data', ROOT / 'ocr_updates'):
        for path in sorted(folder.glob('index-*.json')):
            texts.update(load_json_file(path))
    extend_partial_readings(texts, registered_policies())
    return texts


def supplement_readings(texts, supplements):
    """Attach screened later pages only to the exact opening text they were checked against."""
    for url, item in supplements.items():
        record = texts.get(url)
        if not record or record.get('pages'):
            continue
        start, total = item['start'], item['total']
        original = record['ocr_content']
        if (
            int(record['pages_indexed']) != start
            or int(record['total_pages']) != total
            or hashlib.sha256(original.encode()).hexdigest() != item['original_sha256']
        ):
            continue
        sections = []
        if item.get('lengths'):
            pos = 0
            for number, length in enumerate(item['lengths'], 1):
                sections.append(dict(page_number=number, text=original[pos : pos + length]))
                pos += length + 2
            if len(sections) != start or '\n\n'.join(p['text'] for p in sections) != original:
                raise ValueError(f'Invalid opening page boundaries for {url}')
        else:
            sections.append(dict(page_number=None, text=original))
        extra = sorted((int(n), body) for n, body in item['pages'].items())
        if any(not (start < n <= total and body.strip()) for n, body in extra):
            raise ValueError(f'Invalid supplemental page for {url}')
        sections.extend(dict(page_number=n, text=body) for n, body in extra)
        texts[url] = dict(
            record,
            pages=sections,
            pages_indexed=start + len(extra),
            ocr_content='\n\n'.join(p['text'] for p in sections),
            method='supplemented',
        )


def build():
    source = ROOT / 'archive'
    target = ROOT / '_site'
    target.mkdir(exist_ok=True)
    with chdir(target):
        for pattern in ('*.html', '*.js', '*.css'):
            for path in source.glob(pattern):
                shutil.copy(path, '.')
        shutil.copytree(source / 'data', 'data', dirs_exist_ok=True)
        records = json.loads((ROOT / 'circular-data.json').read_bytes())
        save_compact_json_file({'available': None}, 'data/source-status.json')
        # The chatbot and these pages share one link map; pdf-links.js reads it as a global.
        links = (ROOT / 'epfo/pdf_links.json').read_text(encoding='utf-8')
        Path('pdf-links-data.js').write_text(
            '// Generated from epfo/pdf_links.json by scripts/build_archive.py.\nwindow.PDF_LINKS = '
            + links.strip()
            + ';\n',
            encoding='utf-8',
        )
        texts = archive_texts()
        supplement_readings(texts, load_json_file(source / 'extra-pages.json'))
        years = defaultdict(list)
        for record in records:
            years[year_for(record)].append(record)
        for year, rows in years.items():
            rows.sort(key=lambda row: '-'.join((row.get('date') or '').split('/')[::-1]), reverse=True)
            save_compact_json_file(rows, f'data/circulars-{year}.json')
            index = load_json_file(source / 'data' / f'index-{year}.json')
            for row in rows:
                for field in ('english_pdf_link', 'hindi_pdf_link'):
                    url = row.get(field)
                    if url in texts:
                        index[url] = texts[url]
            save_compact_json_file(index, f'data/index-{year}.json')
        save_compact_json_file(
            {'years': sorted(years, key=lambda y: '' if y == 'Unknown' else y, reverse=True)}, 'data/metadata.json'
        )
        build_static_search_index()
        build_policy_catalogue(Path("data/policies"), load_json_file("data/search/reading-links.json"))
        build_manual_changes(Path('data/map/later-changes.json'))
        build_division_register(Path('data/divisions.json'))
        # Last: it counts what the other builders wrote.
        build_framework(Path('data/framework.json'))


if __name__ == '__main__':
    build()
