"""Read-only quality audit of the corpus: local PDFs, their page texts, circular records and indexed passages.

Nothing it reads is changed. Each part writes one JSON file, so parts can run side by side:

    python -m scripts.audit_corpus hashes    --out-dir <dir>   # SHA-256 of every local PDF; resumes from its cache
    python -m scripts.audit_corpus documents --out-dir <dir>   # metadata of the local PDFs (uses hashes.jsonl if there)
    python -m scripts.audit_corpus pages     --out-dir <dir>   # page texts: encoding, short pages, repeats, near copies
    python -m scripts.audit_corpus records   --out-dir <dir>   # circular-data.json and its links
    python -m scripts.audit_corpus passages  --out-dir <dir>   # search index: provenance, orphans, identifiers

Counts under "heuristics" come from patterns and are not measured accuracy.
"""

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import struct
import sys
import unicodedata
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

INDEX = '_offline_index/circulars.sqlite'
SHORT_PAGE = 80  # characters; the same limit as offline_index.MIN_TEXT_LAYER
EXAMPLES = 15
FIRST_YEAR = 1950

ZERO_WIDTH = re.compile('[\u200b\u200e\u200f\ufeff\u00ad]')
CONTROL = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')
PRIVATE_USE = re.compile('[\ue000-\uf8ff]')
MOJIBAKE = re.compile('\u00e0[\u00a4\u00a5]|\u00e2\u20ac|\u00c3[\u0080-\u00bf]')
# A digit run with a letter that Tesseract confuses with a digit, such as 2O15, l0.04.2O15 or 1l/2009.
DIGIT_LETTER = re.compile(r'(?<![A-Za-z0-9])(?=[0-9OolI|/.-]*\d)(?:\d+[OolI|]+\d[\dOolI|]*|[OolI|]\d{1,3}(?=[./-]\d))')
WORD = re.compile(r'(?<![a-z])[a-z]{4,24}(?![a-z])')  # the words scripts/build_known_words.py counts
MONTHS = 'jan feb mar apr may jun jul aug sep oct nov dec'.split()


def parse_date(value):
    """A real calendar date in the listing's dd/mm/yyyy or the database's yyyy-mm-dd, or None."""
    for pattern in ('%d/%m/%Y', '%Y-%m-%d'):
        try:
            return datetime.strptime((value or '').strip(), pattern).date()
        except ValueError:
            continue
    return None


def date_problem(value, today=None):
    if not (value or '').strip() or value.strip() in ('0000-00-00', '00/00/0000'):
        return 'missing'
    parsed = parse_date(value)
    if parsed is None:
        return 'invalid'
    if parsed > (today or date.today()):
        return 'future'
    return 'before_1950' if parsed.year < FIRST_YEAR else None


def number_problem(value):
    """Why a circular number cannot identify a circular, or None."""
    text = (value or '').strip()
    if not text or re.fullmatch(r'[-./\s]+|n\.?/?a\.?|nil|null|none', text, re.I):
        return 'missing'
    if not re.search(r'\d', text):
        return 'no_digit'
    if len(re.sub(r'\W', '', text)) < 4:
        return 'too_short'
    if parse_date(text.replace('.', '/').replace('-', '/')):
        return 'only_a_date'
    return None


def normal_number(value):
    """Letters and digits only, lower case, without the 'HO No.' the listing adds; used to compare, never to replace."""
    text = unicodedata.normalize('NFKC', value or '').lower()
    return re.sub(r'[\W_]', '', re.sub(r'^\W*(?:(?:ho|pdnass|natrss)\W*)?no\b\W*', '', text))


def number_stem(value):
    """The number without its last part: the dispatch serial, which is usually written by hand."""
    return normal_number(re.sub(r'[/\s-]+\d+\s*$', '', value or ''))


def date_forms(value):
    """The spellings of a date to look for in a page text with spaces removed."""
    d = parse_date(value)
    if not d:
        return set()
    forms = set()
    for day in {str(d.day), f'{d.day:02d}'}:
        for month in {str(d.month), f'{d.month:02d}'}:
            for year in (str(d.year), f'{d.year % 100:02d}'):
                forms |= {f'{day}{sep}{month}{sep}{year}' for sep in '/.-'}
    return forms


def date_on_page(value, text):
    d = parse_date(value)
    if not d:
        return False
    squeezed = re.sub(r'\s', '', text).lower()
    if any(re.search(rf'(?<!\d){re.escape(form)}(?!\d)', squeezed) for form in date_forms(value)):
        return True
    word_date = rf'(?<!\d)0?{d.day}(?:st|nd|rd|th)?[,.-]?{MONTHS[d.month - 1]}[a-z]*[,.-]*{d.year}'
    name_first = rf'{MONTHS[d.month - 1]}[a-z]*[,.-]?0?{d.day}(?:st|nd|rd|th)?[,.-]*{d.year}'
    return bool(re.search(word_date, squeezed) or re.search(name_first, squeezed))


def text_flags(text):
    """Problems visible in one page's characters."""
    flags = set()
    for name, pattern in (
        ('zero_width', ZERO_WIDTH),
        ('control_characters', CONTROL),
        ('private_use_glyphs', PRIVATE_USE),
        ('mojibake', MOJIBAKE),
        ('digit_letter_mix', DIGIT_LETTER),
    ):
        if pattern.search(text):
            flags.add(name)
    if '\ufffd' in text:
        flags.add('replacement_character')
    if len(text.strip()) < SHORT_PAGE:
        flags.add('short_page')
    if unicodedata.normalize('NFC', text) != text:
        flags.add('not_nfc')
    return flags


def unknown_share(text, known):
    """Share of English words that are not in the circulars' vocabulary, or None when there are too few."""
    words = WORD.findall(text.lower())
    if len(words) < 30:
        return None
    return sum(w not in known for w in words) / len(words)


def signature(text, size=5, permutations=64):
    """MinHash of the page or document's word sequences; None when there is too little text."""
    import numpy as np

    words = re.findall(r'\w+', text.lower())
    if len(words) < 40:
        return None
    grams = {zlib.crc32(' '.join(words[i : i + size]).encode()) for i in range(len(words) - size + 1)}
    values = np.fromiter(grams, dtype=np.uint64)
    rng = np.random.default_rng(7)
    a = rng.integers(1, 2**31 - 1, permutations, dtype=np.uint64)[:, None]
    b = rng.integers(0, 2**31 - 1, permutations, dtype=np.uint64)[:, None]
    return ((a * values + b) % np.uint64(4294967291)).min(axis=1)


def near_copies(signatures, bands=16, threshold=0.8):
    """Pairs of keys whose estimated similarity reaches the threshold: [(key, key, similarity)]."""
    buckets = defaultdict(list)
    for key, sig in signatures.items():
        rows = len(sig) // bands
        for band in range(bands):
            buckets[(band, sig[band * rows : (band + 1) * rows].tobytes())].append(key)
    pairs = {}
    for keys in buckets.values():
        for i, first in enumerate(keys[:200]):
            for second in keys[i + 1 : 200]:
                pair = tuple(sorted((first, second)))
                if pair not in pairs:
                    pairs[pair] = float((signatures[first] == signatures[second]).mean())
    return [(a, b, s) for (a, b), s in sorted(pairs.items()) if s >= threshold]


def groups(pairs):
    """Connected groups from pairs."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, *_ in pairs:
        parent[find(a)] = find(b)
    found = defaultdict(list)
    for key in parent:
        found[find(key)].append(key)
    return [sorted(g) for g in found.values()]


def read_only(path):
    return sqlite3.connect(f'file:{Path(path).as_posix().replace(" ", "%20")}?mode=ro', uri=True)


class Tally:
    """Counts with a few examples each."""

    def __init__(self):
        self.counts, self.examples = Counter(), defaultdict(list)

    def add(self, name, example=None):
        self.counts[name] += 1
        if example is not None and len(self.examples[name]) < EXAMPLES:
            self.examples[name].append(example)

    def dump(self):
        return {'counts': dict(sorted(self.counts.items())), 'examples': dict(self.examples)}


# Parts


def audit_hashes(mirror, out_dir, **_):
    cache = out_dir / 'hashes.jsonl'
    done = {}
    if cache.exists():
        for line in cache.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            done[row['path']] = row
    jobs = []
    for folder, dirs, files in os.walk(mirror):
        dirs[:] = [d for d in dirs if d != '_offline_index']
        for name in files:
            if name.lower().endswith('.pdf'):
                path = Path(folder) / name
                rel = path.relative_to(mirror).as_posix()
                stat = path.stat()
                old = done.get(rel)
                if not old or (old['size'], old['mtime']) != (stat.st_size, stat.st_mtime):
                    jobs.append((rel, path, stat))

    def work(job):
        rel, path, stat = job
        digest = hashlib.sha256()
        with path.open('rb') as f:
            head = f.read(1024)
            digest.update(head)
            while block := f.read(1 << 20):
                digest.update(block)
        return dict(path=rel, size=stat.st_size, mtime=stat.st_mtime, sha256=digest.hexdigest(), pdf=b'%PDF' in head)

    with cache.open('a', encoding='utf8') as out, ThreadPoolExecutor(4) as pool:
        for row in pool.map(work, jobs):
            done[row['path']] = row
            out.write(json.dumps(row, ensure_ascii=False) + '\n')
    same = defaultdict(list)
    for row in done.values():
        same[row['sha256']].append(row['path'])
    copies = sorted((sorted(p) for p in same.values() if len(p) > 1), key=lambda p: (-len(p), p))
    return {
        'files': len(done),
        'bytes': sum(r['size'] for r in done.values()),
        'unique_sha256': len(same),
        'identical_groups': len(copies),
        'files_in_identical_groups': sum(map(len, copies)),
        'not_a_pdf': sorted(r['path'] for r in done.values() if not r['pdf']),
        'groups': copies,
    }


def audit_documents(mirror, out_dir, **_):
    db = read_only(mirror / INDEX)
    tally = Tally()
    pages_held = Counter()
    conf = defaultdict(list)
    first = {}
    for doc, page, value, text in db.execute(
        'select cast(c2 as integer), cast(c3 as integer), c5, c0 from pages_content'
    ):
        pages_held[doc] += 1
        if value is not None:
            conf[doc].append(value)
        if page == 1:
            first[doc] = text
    queued = Counter(d for (d,) in db.execute('select doc_id from ocr_queue'))
    numbers = defaultdict(set)
    total = Counter()
    for row in db.execute(
        'select id, rel_path, lang, total_pages, sr_no, subject, ref_no, cir_date, division, error from documents'
    ):
        doc, rel, lang, total_pages, sr_no, subject, ref_no, cir_date, division, error = row
        kind = rel.split('/')[0]
        total[f'{kind}|{lang}|documents'] += 1
        total[f'{kind}|{lang}|pages'] += total_pages or 0
        if error:
            tally.add('unreadable_file', [rel, error])
        if not (mirror / rel).is_file():
            tally.add('indexed_file_no_longer_there', rel)
        held = pages_held[doc]
        if held < (total_pages or 0):
            tally.add('fewer_page_texts_than_pages', [rel, held, total_pages, queued[doc]])
            tally.counts['page_texts_missing'] += total_pages - held
        elif held > (total_pages or 0):
            tally.add('more_page_texts_than_pages', [rel, held, total_pages])
        if held == 0:
            tally.add('no_text_at_all', rel)
        if kind != 'Circulars':
            continue
        tally.counts['circular_files'] += 1
        if sr_no is None:
            tally.add('circular_without_issuer_record', rel)
            continue
        tally.counts['circular_files_with_record'] += 1
        if not (subject or '').strip():
            tally.add('subject_missing', rel)
        if not (division or '').strip():
            tally.add('division_missing', rel)
        if problem := date_problem(cir_date):
            tally.add(f'date_{problem}', [rel, cir_date])
        if problem := number_problem(ref_no):
            tally.add(f'number_{problem}', [rel, ref_no])
        else:
            numbers[normal_number(ref_no)].add((sr_no, cir_date, rel))
        text = first.get(doc, '')
        if len(text) >= SHORT_PAGE:
            if not date_problem(cir_date):
                tally.counts['heuristic_date_checked'] += 1
                if date_on_page(cir_date, text):
                    tally.counts['heuristic_date_seen_on_page_1'] += 1
            if not number_problem(ref_no):
                tally.counts['heuristic_number_checked'] += 1
                if normal_number(ref_no) in normal_number(text):
                    tally.counts['heuristic_number_seen_on_page_1'] += 1
                if len(number_stem(ref_no)) >= 4 and number_stem(ref_no) in normal_number(text):
                    tally.counts['heuristic_number_without_serial_seen_on_page_1'] += 1
    shared = {n: sorted(v) for n, v in numbers.items() if len({s for s, _, _ in v}) > 1}
    low = [d for d, v in conf.items() if sum(v) / len(v) < 60]
    return {
        'totals': dict(sorted(total.items())),
        **tally.dump(),
        'ocr_queue_pages_left': sum(queued.values()),
        'documents_with_mean_ocr_confidence_below_60': len(low),
        'circular_numbers_shared_by_several_records': len(shared),
        'shared_number_examples': dict(list(shared.items())[:EXAMPLES]),
    }


def read_page_share(job):
    """Counts, page flags and document signatures for one share of the documents (runs in its own process)."""
    mirror, share, shares = job
    known = set((ROOT / 'epfo/known_words.txt').read_text(encoding='utf8').lower().split())
    db = read_only(mirror / INDEX)
    paths = dict(db.execute('select id, rel_path from documents'))
    by_method, flagged, documents = defaultdict(Counter), [], []
    lines, signatures, page_hashes = [], {}, []
    docs = defaultdict(list)
    for doc, page, method, conf, text in db.execute(
        'select cast(c2 as integer) d, cast(c3 as integer) p, c4, c5, c0 from pages_content '
        'where cast(c2 as integer) % ? = ? order by d, p',
        (shares, share),
    ):
        flags = text_flags(text)
        unknown = unknown_share(text, known)
        if unknown is not None:
            by_method[method]['pages_with_30_english_words'] += 1
            if unknown >= 0.4:
                flags.add('many_unknown_words')
        by_method[method]['pages'] += 1
        for flag in sorted(flags):
            by_method[method][flag] += 1
            if flag != 'not_nfc':
                flagged.append((flag, [paths[doc], page]))
        shown = '' if unknown is None else f'{unknown:.2f}'
        lines.append((doc, page, f'{doc},{page},{method},{conf or ""},{len(text)},{shown},{" ".join(sorted(flags))}'))
        docs[doc].append((page, text))

    for doc, pages in docs.items():
        seen = Counter()
        for page, text in pages:
            seen.update({x.strip().lower() for x in text.splitlines() if len(x.strip()) > 12})
            if len(text) >= 400:
                squeezed = re.sub(r'\W+', '', text).lower()
                page_hashes.append((hashlib.md5(squeezed.encode()).hexdigest(), doc, page))
        if len(pages) >= 3 and any(n >= max(3, len(pages) * 0.6) for n in seen.values()):
            documents.append(('document_with_repeated_header_or_footer', paths[doc]))
        paragraphs = Counter(
            re.sub(r'\W+', ' ', p).lower().strip()
            for _, text in pages
            for p in re.split(r'\n\s*\n', text)
            if len(p) > 200
        )
        if any(n > 1 for n in paragraphs.values()):
            documents.append(('document_with_repeated_paragraph', paths[doc]))
        sig = signature('\n'.join(t for _, t in pages)[:60000])
        if sig is not None:
            signatures[doc] = sig
    return paths, dict(by_method), flagged + documents, lines, signatures, page_hashes


def audit_pages(mirror, out_dir, workers=4, **_):
    paths = dict(read_only(mirror / INDEX).execute('select id, rel_path from documents'))
    by_method, tally = defaultdict(Counter), Tally()
    lines, signatures, page_hashes = [], {}, defaultdict(list)
    with ProcessPoolExecutor(workers) as pool:
        for _, methods, flagged, rows, signed, hashed in pool.map(
            read_page_share, [(mirror, share, workers) for share in range(workers)]
        ):
            for method, counts in methods.items():
                by_method[method].update(counts)
            for name, example in flagged:
                tally.add(name, example)
            lines += rows
            signatures |= signed
            for digest, doc, page in hashed:
                page_hashes[digest].append((doc, page))
    header = 'doc_id,page,method,confidence,characters,unknown_word_share,flags\n'
    (out_dir / 'page_flags.csv').write_text(
        header + '\n'.join(line for *_, line in sorted(lines)) + '\n', encoding='utf8', newline='\n'
    )
    pairs = near_copies(signatures)
    near = groups(pairs)
    return {
        'by_method': {m: dict(sorted(c.items())) for m, c in by_method.items()},
        **tally.dump(),
        'identical_page_text_groups': sum(len(v) > 1 for v in page_hashes.values()),
        'documents_compared': len(signatures),
        'near_copy_pairs': len(pairs),
        'near_copy_groups': len(near),
        'documents_in_near_copy_groups': sum(map(len, near)),
        'near_copies': [[paths[a], paths[b], round(s, 2)] for a, b, s in pairs],
    }


def audit_records(mirror, out_dir, **_):
    records = json.loads((ROOT / 'circular-data.json').read_bytes())
    links = json.loads((ROOT / 'epfo/pdf_links.json').read_bytes())
    old, resolved = links['old_prefix'], links['links']
    tally = Tally()
    keys, numbers, urls = defaultdict(list), defaultdict(set), defaultdict(list)
    for i, r in enumerate(records):
        title = (r.get('title') or '').strip()
        example = [i, title[:90]]
        if problem := date_problem(r.get('date')):
            tally.add(f'date_{problem}', example + [r.get('date')])
        if problem := number_problem(r.get('circular_no')):
            tally.add(f'number_{problem}', example + [r.get('circular_no')])
        else:
            numbers[normal_number(r['circular_no'])].add(i)
        for field in ('title', 'division'):
            if not (r.get(field) or '').strip():
                tally.add(f'{field}_missing', example)
        keys[(re.sub(r'\W+', ' ', title).lower().strip(), r.get('date'))].append(i)
        found = [r[f] for f in ('english_pdf_link', 'hindi_pdf_link') if (r.get(f) or '').strip()]
        if not found:
            tally.add('record_without_link', example)
        elif not r.get('english_pdf_link'):
            tally.add('hindi_link_only', example)
        for url in found:
            urls[url].append(i)
    status = Counter()
    for url in urls:
        parts = urlsplit(url)
        if parts.scheme not in ('http', 'https') or '.' not in parts.netloc:
            kind = 'malformed'
        elif not unquote(parts.path).lower().endswith('.pdf'):
            kind = 'not_a_pdf_address'
        elif url.startswith(old):
            path = unquote(url[len(old) :])
            mapped = url[len(old) :] in resolved or path in resolved
            local = (mirror / 'Circulars' / path).is_file()
            kind = f'retired_site_{"mapped" if mapped else "unmapped"}_{"local" if local else "no_local"}'
        elif 'pmvbry-cdn' in parts.netloc:
            kind = 'current_site'
        else:
            kind = f'other_host:{parts.netloc}'
        status[kind] += 1
        tally.add(f'link_{kind}', url)
    repeated = [v for (t, _), v in keys.items() if t and len(v) > 1]
    return {
        'records': len(records),
        **tally.dump(),
        'unique_links': len(urls),
        'links_used_by_several_records': sum(len(set(v)) > 1 for v in urls.values()),
        'same_title_and_date_groups': len(repeated),
        'numbers_shared_by_several_records': sum(len(v) > 1 for v in numbers.values()),
        'link_status': dict(status.most_common()),
    }


def faiss_total(path):
    """Vector count from the header of a flat FAISS index, without loading the vectors."""
    with open(path, 'rb') as f:
        kind, _, total = struct.unpack('<4siq', f.read(16))
    return total if kind in (b'IxFI', b'IxF2', b'IxFl', b'IxMp', b'IxM2') else None


def audit_passages(mirror, out_dir, index_dir=None, **_):
    index_dir = Path(index_dir or ROOT / 'vector_store/data_index')
    offline = {
        rel: pages for rel, pages in read_only(mirror / INDEX).execute('select rel_path, total_pages from documents')
    }
    records = json.loads((ROOT / 'circular-data.json').read_bytes())
    recorded = {unquote(r[f]) for r in records for f in ('english_pdf_link', 'hindi_pdf_link') if r.get(f)}
    old = json.loads((ROOT / 'epfo/pdf_links.json').read_bytes())['old_prefix']
    tally, provenance = Tally(), defaultdict(Counter)
    sources = defaultdict(lambda: defaultdict(set))
    texts = Counter()
    count = highest = 0
    for number, text, meta in read_only(index_dir / 'faiss_index.passages.db').execute(
        'select id, text, metadata from passages order by id'
    ):
        meta = json.loads(meta)
        count, highest = count + 1, number
        added = meta.get('added_by') or ('policy_evidence' if meta.get('policy_document_id') else 'first_import')
        provenance[added][str(meta.get('page_provenance'))] += 1
        source = unquote(str(meta.get('source_pdf') or ''))
        if not source:
            tally.add('passage_without_source', number)
        for field in ('date', 'circular_no', 'title'):
            if meta.get(field):
                sources[source][field].add(str(meta[field]).strip())
        sources[source]['added_by'].add(added)
        sources[source]['provenance'].add(str(meta.get('page_provenance')))
        if not meta.get('date'):
            tally.add('passage_without_date', number)
        if not meta.get('circular_no'):
            tally.add('passage_without_circular_no', number)
        if len(text.strip()) < SHORT_PAGE:
            tally.add('short_passage', number)
        texts[hashlib.md5(re.sub(r'\s+', ' ', text).strip().encode()).digest()] += 1
        for flag in text_flags(text) - {'short_page', 'not_nfc'}:
            tally.add(f'text_{flag}', number)
        if source.startswith(old) and meta.get('page_provenance') == 'physical_pdf_page':
            pages = offline.get('Circulars/' + source[len(old) :])
            if pages and isinstance(meta.get('page_number'), int) and not 1 <= meta['page_number'] <= pages:
                tally.add('page_number_outside_pdf', [number, meta['page_number'], pages])
    folded = defaultdict(set)
    for source, seen in sources.items():
        folded[source.lower()].add(source)
        for field in ('date', 'circular_no', 'title'):
            values = {parse_date(v) or v for v in seen[field]} if field == 'date' else seen[field]
            if field == 'circular_no':
                values = {normal_number(v) for v in values}
            if len(values) == 1 and len(seen[field]) > 1:
                tally.add(f'source_with_one_{field}_written_differently', source)
            if len(values) > 1:
                tally.add(f'source_with_several_{field}s', [source, sorted(seen[field])[:4]])
        if seen['provenance'] <= {'None', 'document_only'}:
            tally.add('source_without_any_physical_page', source)
        if source.startswith(old):
            tally.counts['circular_sources'] += 1
            if source not in recorded:
                tally.add('circular_source_not_in_circular_data', source)
            if 'Circulars/' + source[len(old) :] not in offline:
                tally.add('circular_source_without_local_pdf', source)
    missing = sorted(u for u in recorded if u.startswith(old) and u not in sources)
    return {
        'passages': count,
        'ids_contiguous_from_0': highest + 1 == count,
        'faiss_vectors': faiss_total(index_dir / 'faiss_index.index'),
        'sources': len(sources),
        'provenance_by_origin': {k: dict(v) for k, v in provenance.items()},
        **tally.dump(),
        'sources_differing_only_in_case': [sorted(v) for v in folded.values() if len(v) > 1],
        'repeated_passage_texts': sum(n - 1 for n in texts.values() if n > 1),
        'recorded_links_without_passages': len(missing),
        'recorded_links_without_passages_examples': missing[:EXAMPLES],
    }


DOTTED_DATE = re.compile(r'(?<![\d/.-])(\d{1,2})([./-])(\d{1,2})\2(\d{3,4}|\d{2})(?![\d/.-]*\d)')


def impossible_dates(text):
    """(dates that cannot exist, dates found) among those written like 26.05.2017. "26.05.207" cannot exist."""
    found = DOTTED_DATE.findall(text or '')
    possible = sum(
        1 <= int(d) <= 31 and 1 <= int(m) <= 12 and (len(y) == 2 or 1900 <= int(y) <= 2035) for d, _, m, y in found
    )
    return len(found) - possible, len(found)


def audit_dates(mirror, out_dir, index_dir=None, **_):
    """Dates damaged by the reading, for each way of reading and for each origin of the indexed passages."""
    index_dir = Path(index_dir or ROOT / 'vector_store/data_index')
    pages, passages = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for method, body in read_only(mirror / INDEX).execute('select c4, c0 from pages_content'):
        for i, n in enumerate(impossible_dates(body)):
            pages[method][i] += n
    for text, meta in read_only(index_dir / 'faiss_index.passages.db').execute('select text, metadata from passages'):
        origin = json.loads(meta).get('added_by') or 'first_import'
        for i, n in enumerate(impossible_dates(text)):
            passages[origin][i] += n
    return {
        'meaning': '[impossible dates, dates found], for dates written like 26.05.2017',
        'pages_by_method': dict(pages),
        'passages_by_origin': dict(passages),
    }


def audit_language_order(mirror, out_dir, size=24, seed=3, **_):
    """Read a sample of Hindi first pages again with Tesseract, in both orders of the languages."""
    from concurrent.futures import ThreadPoolExecutor

    from epfo import offline_index as oi

    oi.configure_tesseract(Path(os.environ['TESSDATA_PREFIX']) if os.environ.get('TESSDATA_PREFIX') else None)
    rows = read_only(mirror / INDEX).execute(
        """select d.rel_path, d.cir_date from documents d join pages_content p on cast(p.c2 as integer) = d.id
        where p.c3 = 1 and p.c4 = 'ocr_hin_eng' and d.cir_date > '2006' and p.c5 > 75"""
    )
    rows = random.Random(seed).sample(sorted(rows), size)
    out = {}
    for languages in ('hin+eng', 'eng+hin'):
        with ThreadPoolExecutor(3) as pool:
            read = list(pool.map(oi.ocr_page, [mirror / path for path, _ in rows], [1] * size, [languages] * size))
        dates = [impossible_dates(text) for text, _ in read]
        out[languages] = {
            'pages': len(read),
            'impossible_dates': sum(d[0] for d in dates),
            'dates': sum(d[1] for d in dates),
            'listing_date_seen': sum(bool(date_on_page(row[1], text)) for row, (text, _) in zip(rows, read)),
            'hindi_words': sum(len(re.findall('[\u0900-\u097f]+', text)) for text, _ in read),
            'mean_confidence': round(sum(c for _, c in read) / len(read), 1),
        }
    return out


PARTS = {
    'dates': audit_dates,
    'language_order': audit_language_order,
    'hashes': audit_hashes,
    'documents': audit_documents,
    'pages': audit_pages,
    'records': audit_records,
    'passages': audit_passages,
}


def main(argv=None):
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('part', choices=PARTS)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--mirror', default=os.environ.get('OFFLINE_INDEX_ROOT'), help='local copy of the old site')
    parser.add_argument('--index-dir', type=Path)
    args = parser.parse_args(argv)
    if not args.mirror:
        sys.exit('Set OFFLINE_INDEX_ROOT or --mirror to the local copy of the website.')
    mirror = Path(args.mirror.strip('\'"'))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = PARTS[args.part](mirror=mirror, out_dir=args.out_dir, index_dir=args.index_dir)
    target = args.out_dir / f'{args.part}.json'
    target.write_text(json.dumps(result, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n')
    print(f'Wrote {target}')


if __name__ == '__main__':
    main()
