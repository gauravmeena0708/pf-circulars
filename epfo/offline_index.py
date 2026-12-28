"""Offline full-text index of the EPFO website circulars folder (``EPFINDIA WEBSITE``).

One SQLite file holds every local PDF (English and Hindi) with its website metadata and its page
text, searchable through FTS5:

* pages with a text layer are read in full, every page, with PyMuPDF;
* scanned pages are read with local Tesseract only (no service, no token), at 300 dpi, every page
  (or only the first ``ocr_pages`` when a limit is given); English files with ``eng``, Hindi files
  with ``eng+hin`` (in the other order Tesseract drops digits: "26.05.2017" becomes "26.05.207");
* the letterhead at the top of page 1 (organisation name, ministry, address, phone, website and the
  OCR noise these produce) is removed, since the website metadata already gives subject, number,
  date and division.

The work is split so that the slow part can run unattended and resume: ``scan`` registers documents
and reads text layers (minutes), ``ocr`` works through the queued scanned pages (hours), ``search``
queries the index, and ``export_pf_circular`` writes available pages back to the pf-circular site data.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

URL_BASE = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/'
HINDI_OCR = 'eng+hin'  # English first: the other order loses digits in dates and numbers
MIN_TEXT_LAYER = 80  # characters on a page before it counts as having a text layer
THIN_TEXT = 1200  # a page with less typed text than this that is mostly an image is also OCRed
IMAGE_COVER = 0.5  # share of the page area covered by images for that rule
# Most website scans are 150 dpi images: 300 dpi is an exact 2x; 250 dpi (1.67x) made Tesseract drop paragraphs.
OCR_DPI = 300
MAX_RENDER_PX = 9000  # longest side of an OCR render in pixels (Tesseract's limit is 32767)
DEVANAGARI = re.compile('[\u0900-\u097f]')

SCHEMA = """
create table if not exists documents (
    id integer primary key,
    rel_path text unique not null,      -- path below the website folder, with forward slashes
    folder text not null,
    filename text not null,
    size integer, mtime real,
    lang text not null,                 -- 'en' or 'hi'
    total_pages integer,
    sr_no integer, subject text, ref_no text, cir_date text, doc_type text,
    division text, sub_division text, financial_year text,
    english_twin text,                  -- for a Hindi copy: rel_path of the English file
    text_pages integer default 0, ocr_pages integer default 0, ocr_skipped integer default 0,
    error text, scanned_at text
);
create table if not exists ocr_queue (
    doc_id integer not null, page_no integer not null, lang text not null, priority real not null,
    primary key (doc_id, page_no)
);
create virtual table if not exists pages using fts5(
    body, subject, doc_id unindexed, page_no unindexed, method unindexed, conf unindexed,
    tokenize = 'unicode61 remove_diacritics 2'
);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(db_path, timeout=60)
    db.execute('pragma journal_mode=wal')
    db.executescript(SCHEMA)
    return db


# --- Letterhead removal ---------------------------------------------------------------------------

# Where the body of a letter starts: reference number, addressee, subject, date or document type.
ANCHOR = re.compile(
    r'^\s*(?:(?:F\.?\s*|File\s*|E[-\s]?File\s*|HO\s*|Letter\s*)?No\s*[.:\-]|Ref\b|To\s*,?\s*$|To\s*,|Sub(?:ject)?\b|'
    r'Date[d]?\s*[:\-]|OFFICE\s+(?:ORDER|MEMORANDUM)|CIRCULAR\b|NOTIFICATION\b|MEMORANDUM\b|Madam|Sir\b|'
    r'सं\.|संख्या|क्र\.|विषय|दिनांक|सेवा\s*में|प्रति\b)',
    re.I,
)
LETTERHEAD = re.compile(
    r'provident\s*fund|organi[sz]ation|ministry\s+of|bhavishya|bhikaiji|cama\s*place|head\s*office|'
    r'epfindia|www\.|e-?mail|phone|fax|tele\s*(phone|fax)?|govt\.?\s*of\s*india|government\s+of\s+india|'
    r'web\s+circulation|speed\s+post|regional\s+office|zonal\s+office|academy|pdnass|natrss|janakpuri|new\s+delhi',
    re.I,
)
HEADER_LINES = 30  # the letterhead never runs longer than this
# Common words of real English sentences; OCR of Hindi print read as English rarely produces two of them.
COMMON_WORDS = set(
    'the of to and in for is are was be by on with as at this that from all has have an it may shall will under '
    'not no any been which who whose their such these those its per also or if regarding reg dated please'.split()
)


def real_line(line: str) -> bool:
    """A line of actual content: Hindi script, or at least two common English words."""
    if len(DEVANAGARI.findall(line)) >= 3:
        return True
    return sum(t.lower() in COMMON_WORDS for t in re.findall(r'[A-Za-z]+', line)) >= 2


def garbage_line(line: str) -> bool:
    """OCR noise: mostly symbols, or Latin letters read from Hindi print, with no real words."""
    text = line.strip()
    if not text or real_line(text):
        return False
    alnum = sum(ch.isalnum() for ch in text) / len(text)
    words = [t for t in re.findall(r'[A-Za-z]+', text) if len(t) >= 3]
    return alnum < 0.6 or not any(t.lower() in COMMON_WORDS for t in words)


def strip_letterhead(text: str) -> str:
    """Remove the letterhead from the top of page 1.

    Everything above the first reference/addressee/subject line is letterhead, except real sentences.
    Without such a line, letterhead and noise lines are removed only until the first real sentence.
    """
    lines = text.split('\n')
    anchor = next((i for i, line in enumerate(lines[:HEADER_LINES]) if line.strip() and ANCHOR.search(line)), None)
    if anchor is not None:
        head = [line for line in lines[:anchor] if real_line(line) and not LETTERHEAD.search(line)]
        return re.sub(r'\n{3,}', '\n\n', '\n'.join(head + lines[anchor:])).strip()
    out, in_head = [], True
    for i, line in enumerate(lines):
        if in_head and i < HEADER_LINES and line.strip():
            if LETTERHEAD.search(line) or garbage_line(line):
                continue
            in_head = False
        out.append(line)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(out)).strip()


def tidy(text: str) -> str:
    text = re.sub(r'[ \t]+\n', '\n', text.replace('\r', ''))
    return re.sub(r'\n{3,}', '\n\n', text).strip()


# --- Website metadata -----------------------------------------------------------------------------


@dataclass
class Meta:
    row: dict
    lang: str
    english_twin: str | None


def metadata_by_file(rows: list[dict]) -> dict[str, Meta]:
    """Website rows keyed by lower-case PDF file name, for the English and the Hindi file of each circular."""
    out: dict[str, Meta] = {}
    for row in rows:
        eng = (row.get('link_eng') or '').strip()
        hin = (row.get('link_hindi') or '').strip()
        hindi_title = bool(DEVANAGARI.search(row.get('subject') or ''))
        if eng:
            out.setdefault(eng.lower(), Meta(row, 'hi' if hindi_title and not hin else 'en', None))
        if hin:
            out.setdefault(hin.lower(), Meta(row, 'hi', eng or None))
    return out


def file_lang(name: str, meta: Meta | None) -> str:
    if meta:
        return meta.lang
    return 'hi' if re.search(r'hindi|_hin\b', name, re.I) or DEVANAGARI.search(name) else 'en'


def priority(row: dict | None, total_pages: int) -> float:
    """Recent circulars first, short documents before long ones (lower is sooner)."""
    year = 0
    if row and row.get('cir_date') and str(row['cir_date'])[:4].isdigit():
        year = int(str(row['cir_date'])[:4])
    return -year * 1000 + min(total_pages, 999)


# --- Scan: register documents and read text layers ------------------------------------------------


def scan(db: sqlite3.Connection, root: Path, rows: list[dict], ocr_pages: int | None = None, log=print) -> dict:
    """Register every PDF under ``root``, read text-layer pages in full and queue scanned pages for OCR.

    Unchanged files (same size and modification time) are skipped, so later runs only add new PDFs.
    ``ocr_pages`` limits OCR to the first pages of each document; None queues every scanned page.
    """
    import pymupdf

    def within(number: int) -> bool:
        return ocr_pages is None or number < ocr_pages

    meta = metadata_by_file(rows)
    known = {r[0]: (r[1], r[2]) for r in db.execute('select rel_path, size, mtime from documents')}
    stats = dict(files=0, new=0, unchanged=0, text_pages=0, queued=0, errors=0)
    for path in sorted(root.rglob('*')):
        if path.suffix.lower() != '.pdf':
            continue
        stats['files'] += 1
        rel = path.relative_to(root).as_posix()
        st = path.stat()
        if known.get(rel) == (st.st_size, st.st_mtime):
            stats['unchanged'] += 1
            continue
        m = meta.get(path.name.lower())
        row = m.row if m else {}
        lang = file_lang(path.name, m)
        old = db.execute('select id from documents where rel_path = ?', (rel,)).fetchone()
        if old:
            db.execute('delete from pages where doc_id = ?', (str(old[0]),))
            db.execute('delete from ocr_queue where doc_id = ?', (old[0],))
            db.execute('delete from documents where id = ?', (old[0],))
        cur = db.execute(
            'insert into documents (rel_path, folder, filename, size, mtime, lang, sr_no, subject, ref_no, cir_date, '
            'doc_type, division, sub_division, financial_year, english_twin, scanned_at) '
            'values (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
            (
                rel,
                path.parent.name,
                path.name,
                st.st_size,
                st.st_mtime,
                lang,
                row.get('sr_no'),
                (row.get('subject') or '').strip() or None,
                row.get('ref_no'),
                row.get('cir_date'),
                row.get('doc_type'),
                row.get('division'),
                row.get('sub_division'),
                row.get('financial_year'),
                m.english_twin if m else None,
                datetime.now().isoformat(timespec='seconds'),
            ),
        )
        doc_id = cur.lastrowid
        stats['new'] += 1
        try:
            document = pymupdf.open(path)
            total = len(document)
            text_pages = skipped = queued = 0
            for number in range(total):
                page = document[number]
                text = tidy(page.get_text())
                if len(text) >= MIN_TEXT_LAYER:
                    thin = len(text) < THIN_TEXT
                    if number == 0:
                        text = strip_letterhead(text)
                    add_page(db, doc_id, number + 1, text, 'text', None, row.get('subject'))
                    text_pages += 1
                    if within(number) and thin and image_coverage(page) > IMAGE_COVER:
                        # typed text over a scan (often just the subject line): OCR too, keep the longer
                        db.execute(
                            'insert or replace into ocr_queue values (?,?,?,?)',
                            (doc_id, number + 1, ocr_languages(lang), priority(row, total)),
                        )
                        queued += 1
                elif within(number):
                    db.execute(
                        'insert or replace into ocr_queue values (?,?,?,?)',
                        (doc_id, number + 1, ocr_languages(lang), priority(row, total)),
                    )
                    queued += 1
                else:
                    skipped += 1
            db.execute(
                'update documents set total_pages=?, text_pages=?, ocr_skipped=? where id=?',
                (total, text_pages, skipped, doc_id),
            )
            stats['text_pages'] += text_pages
            stats['queued'] += queued
        except Exception as error:  # damaged or encrypted PDFs are recorded, not fatal
            db.execute('update documents set error=? where id=?', (str(error)[:300], doc_id))
            stats['errors'] += 1
        if stats['new'] % 200 == 0:
            db.commit()
            log(f'  scanned {stats["new"]} new files ({stats["text_pages"]} text pages, {stats["queued"]} queued)')
    db.commit()
    return stats


def image_coverage(page) -> float:
    """Share of the page area covered by images (overlaps counted twice, so it can exceed 1)."""
    area = abs(page.rect)
    if not area:
        return 0.0
    try:
        return sum(abs(r) for img in page.get_images() for r in page.get_image_rects(img[0])) / area
    except Exception:
        return 0.0


def add_page(db, doc_id: int, page_no: int, text: str, method: str, conf: float | None, subject: str | None) -> None:
    db.execute(
        'insert into pages (body, subject, doc_id, page_no, method, conf) values (?,?,?,?,?,?)',
        (text, subject or '', str(doc_id), page_no, method, conf),
    )


def requeue(db: sqlite3.Connection, root: Path, first_pages: int = 5, log=print) -> dict:
    """Queue pages for a fresh OCR pass: every page OCRed before, every page skipped by an earlier page limit,
    and text-layer pages that are thin typed text over a scan. Each new reading replaces the stored text only
    when it is longer. The first ``first_pages`` pages of each document go first, without limiting the export.
    """
    import pymupdf

    stored: dict[int, dict[int, tuple[str, int]]] = {}
    for doc, page_no, method, length in db.execute('select doc_id, page_no, method, length(body) from pages'):
        stored.setdefault(int(doc), {})[int(page_no)] = (method, length or 0)
    stats = dict(documents=0, ocr_again=0, never_ocred=0, thin_text=0, errors=0)
    docs = db.execute('select id, rel_path, lang, total_pages, cir_date from documents order by id').fetchall()
    for doc_id, rel, lang, total, cir_date in docs:
        pages = stored.get(doc_id, {})
        try:
            document = None
            base = priority({'cir_date': cir_date}, total or 0)
            for page_no in range(1, (total or 0) + 1):
                method, length = pages.get(page_no, (None, 0))
                if method and method.startswith('ocr'):
                    kind = 'ocr_again'
                elif method is None:
                    kind = 'never_ocred'
                elif length < THIN_TEXT:
                    document = document or pymupdf.open(root / rel)
                    if image_coverage(document[page_no - 1]) <= IMAGE_COVER:
                        continue
                    kind = 'thin_text'
                else:
                    continue
                db.execute(
                    'insert or replace into ocr_queue values (?,?,?,?)',
                    (
                        doc_id,
                        page_no,
                        ocr_languages(lang),
                        base + (0 if page_no <= first_pages else 1e7),
                    ),
                )
                stats[kind] += 1
            db.execute('update documents set ocr_skipped = 0 where id = ?', (doc_id,))
            stats['documents'] += 1
        except Exception as error:
            stats['errors'] += 1
            log(f'  {rel}: {error}')
    db.commit()
    return stats


# --- OCR ------------------------------------------------------------------------------------------


def configure_tesseract(tessdata: Path | None = None, exe: Path | None = None) -> None:
    import pytesseract

    if tessdata:
        os.environ['TESSDATA_PREFIX'] = str(tessdata)
    exe = exe or Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe')
    if exe.exists():
        pytesseract.pytesseract.tesseract_cmd = str(exe)


def ocr_page(pdf_path: Path, page_no: int, lang: str, dpi: int = OCR_DPI) -> tuple[str, float]:
    """Tesseract text and mean word confidence (0-100) for one page; flattens tinted scans that come out empty."""
    import pymupdf
    import pytesseract
    from PIL import Image

    from scripts.ocr_local_circulars import flatten_background

    page = pymupdf.open(pdf_path)[page_no - 1]
    longest = max(page.rect.width, page.rect.height) / 72  # inches; cap very large pages
    # Cap only truly huge renders: scans saved at poster page sizes still need ~250 dpi or paragraphs go missing.
    pixmap = page.get_pixmap(dpi=min(dpi, int(MAX_RENDER_PX / max(longest, 1))))
    image = Image.frombytes('RGB', (pixmap.width, pixmap.height), pixmap.samples)

    def run(img, config=''):
        # One Tesseract pass: words with confidences, put back into lines and paragraphs.
        data = pytesseract.image_to_data(img, lang=lang, config=config, output_type=pytesseract.Output.DICT)
        lines: dict[tuple, list[str]] = {}
        confs = []
        for i, word in enumerate(data['text']):
            if not word.strip() or float(data['conf'][i]) < 0:
                continue
            key = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
            lines.setdefault(key, []).append(word)
            confs.append(float(data['conf'][i]))
        text, last = [], None
        for key in sorted(lines):
            if last and key[:2] != last[:2]:
                text.append('')  # paragraph break
            text.append(' '.join(lines[key]))
            last = key
        return tidy('\n'.join(text)), (sum(confs) / len(confs) if confs else 0.0)

    text, conf = run(image)
    if len(text) < MIN_TEXT_LAYER:
        retry = run(flatten_background(image), '--psm 6')
        if len(retry[0]) > len(text):
            text, conf = retry
    return text, conf


def free_ram_gb() -> float:
    try:
        import psutil

        return psutil.virtual_memory().available / 2**30
    except Exception:
        return 99.0


def ocr_languages(lang: str) -> str:
    return HINDI_OCR if lang == 'hi' else 'eng'


def ocr_queue(
    db_path: Path,
    root: Path,
    limit: int | None = None,
    min_free_gb: float = 1.5,
    log=print,
    worker: int = 0,
    workers: int = 1,
) -> dict:
    """OCR queued pages in priority order, committing after each page so a stopped run resumes where it left off.

    Several processes can share the queue: worker ``k`` of ``n`` takes the documents whose id modulo ``n`` is ``k``.
    """
    import time

    db = connect(db_path)
    done = failed = 0
    started = time.time()
    while limit is None or done + failed < limit:
        item = db.execute(
            'select q.doc_id, q.page_no, q.lang, d.rel_path, d.subject from ocr_queue q join documents d on d.id = q.doc_id '
            'where q.doc_id % ? = ? order by q.priority, q.doc_id, q.page_no limit 1',
            (workers, worker),
        ).fetchone()
        if not item:
            break
        while free_ram_gb() < min_free_gb:
            log(f'  low memory ({free_ram_gb():.1f} GB free): waiting')
            time.sleep(30)
        doc_id, page_no, lang, rel, subject = item
        try:
            if lang == 'hin+eng':  # queued before the order was corrected
                lang = HINDI_OCR
            text, conf = ocr_page(root / rel, page_no, lang)
            if page_no == 1:
                text = strip_letterhead(text)
            typed = db.execute(
                'select rowid, length(body) from pages where doc_id = ? and page_no = ?', (str(doc_id), page_no)
            ).fetchall()
            if not typed or len(text) > max(n for _, n in typed):
                for rowid, _ in typed:  # thin text layer over a scan: the OCR text replaces it
                    db.execute('delete from pages where rowid = ?', (rowid,))
                add_page(db, doc_id, page_no, text, 'ocr_' + lang.replace('+', '_'), round(conf, 1), subject)
                db.execute('update documents set ocr_pages = ocr_pages + 1 where id = ?', (doc_id,))
            done += 1
        except Exception as error:
            db.execute('update documents set error = ? where id = ?', (f'OCR p{page_no}: {error}'[:300], doc_id))
            failed += 1
        db.execute('delete from ocr_queue where doc_id = ? and page_no = ?', (doc_id, page_no))
        db.commit()
        if (done + failed) % 50 == 0:
            left = db.execute('select count(*) from ocr_queue').fetchone()[0]
            rate = (time.time() - started) / max(done + failed, 1)
            log(
                f'  OCR {done} pages done, {failed} failed, {left} left (~{left * rate / 3600:.1f} h at {rate:.1f} s/page)'
            )
    db.close()
    return dict(done=done, failed=failed)


# --- Search ---------------------------------------------------------------------------------------


def fts_query(text: str) -> str:
    """Plain words are ANDed; quoted phrases, OR, NOT and prefix* pass through as FTS5 syntax."""
    if re.search(r'"|\bOR\b|\bNOT\b|\bAND\b|\*|NEAR\(', text):
        return text
    words = re.findall(r'[\w\u0900-\u097f]+', text)
    return ' '.join(f'"{w}"' for w in words)


def search(
    db: sqlite3.Connection,
    query: str,
    root: Path,
    limit: int = 20,
    year_from: int | None = None,
    year_to: int | None = None,
    division: str | None = None,
    lang: str | None = None,
) -> list[dict]:
    """Best-matching pages, one row per document (its best page), newest first among equal ranks."""
    where, args = ['pages match ?'], [fts_query(query)]
    if year_from:
        where.append("substr(d.cir_date,1,4) >= ?")
        args.append(str(year_from))
    if year_to:
        where.append("substr(d.cir_date,1,4) <= ?")
        args.append(str(year_to))
    if division:
        where.append('d.division like ?')
        args.append(f'%{division}%')
    if lang:
        where.append('d.lang = ?')
        args.append(lang)
    sql = (
        "select d.id, d.rel_path, d.cir_date, d.subject, d.ref_no, d.division, d.lang, p.page_no, p.method, "
        "p.rowid, bm25(pages) as score "
        "from pages p join documents d on d.id = cast(p.doc_id as integer) "
        f"where {' and '.join(where)} order by score"
    )
    # Read ranked pages until there are enough documents: a limit on pages would let one long
    # document push out others. Snippets are slow, so they are made only for the pages returned.
    snippet = "select snippet(pages, 0, '[', ']', ' … ', 18) from pages where pages match ? and rowid = ?"
    seen, out = set(), []
    for r in db.execute(sql, args):
        if r[0] in seen:
            continue
        seen.add(r[0])
        out.append(
            dict(
                date=r[2],
                subject=r[3],
                ref_no=r[4],
                division=r[5],
                lang=r[6],
                page=r[7],
                method=r[8],
                snippet=re.sub(r'\s+', ' ', db.execute(snippet, (args[0], r[9])).fetchone()[0] or ''),
                path=str(root / r[1]).replace('/', os.sep),
            )
        )
        if len(out) >= limit:
            break
    return out


# --- Export to pf-circular ------------------------------------------------------------------------


def document_text(db: sqlite3.Connection, doc_id: int, max_pages: int | None = None) -> tuple[str, int, set]:
    rows = db.execute(
        'select page_no, body, method from pages where doc_id = ? and (? is null or cast(page_no as integer) <= ?) order by cast(page_no as integer)',
        (str(doc_id), max_pages, max_pages),
    ).fetchall()
    return '\n\n'.join(r[1] for r in rows if r[1]), len(rows), {r[2] for r in rows}


def export_pf_circular(db: sqlite3.Connection, repo: Path, max_pages: int | None = None, log=print) -> dict:
    """Write all available text unless an explicit page limit is given.

    Each website PDF URL is updated in the shard that already holds it, or else in the shard whose
    ``circulars-<year>.json`` lists it; records are replaced only when the new text is not shorter
    after letterhead removal is allowed for (at least 60% of the old length) or covers more pages.
    """
    if max_pages is not None and max_pages < 1:
        raise ValueError('--max-pages must be positive')
    data = repo / 'data'
    shard_of: dict[str, str] = {}
    shards: dict[str, dict] = {}
    for path in sorted(data.glob('index-*.json')):
        year = path.stem.removeprefix('index-')
        shards[year] = json.loads(path.read_text(encoding='utf-8'))
        for url in shards[year]:
            shard_of[url] = year
    for path in sorted(data.glob('circulars-*.json')):
        year = path.stem.removeprefix('circulars-')
        for c in json.loads(path.read_text(encoding='utf-8')):
            url = c.get('english_pdf_link') or ''
            if url and url not in shard_of:
                shard_of[url] = year
                shards.setdefault(year, {})
    stats = dict(updated=0, added=0, kept=0, not_listed=0, partial=0)
    changed = set()
    now = datetime.now().astimezone().isoformat(timespec='seconds')
    # One pass over the pages table: filtering the FTS table by doc_id scans it in full each time.
    by_doc: dict[str, list] = {}
    for doc, page_no, body, method in db.execute(
        'select doc_id, page_no, body, method from pages where ? is null or cast(page_no as integer) <= ?',
        (max_pages, max_pages),
    ):
        by_doc.setdefault(str(doc), []).append((int(page_no), body, method))
    for doc_id, rel, total in db.execute("select id, rel_path, total_pages from documents where lang = 'en'"):
        url = URL_BASE + rel.split('Circulars/', 1)[-1] if rel.startswith('Circulars/') else None
        year = shard_of.get(url) if url else None
        if not year:
            stats['not_listed'] += 1
            continue
        rows = sorted(row for row in by_doc.get(str(doc_id), []) if (row[1] or '').strip())
        text = '\n\n'.join(r[1] for r in rows if r[1])
        pages, methods = len(rows), {r[2] for r in rows}
        if not text:
            continue
        old = shards[year].get(url) or {}
        old_text, old_pages = old.get('ocr_content') or '', int(old.get('pages_indexed') or 0)
        if old_pages > pages or (old and len(text) < 0.6 * len(old_text) and not (old_pages and pages > old_pages)):
            stats['kept'] += 1
            continue
        page_texts = list(old.get('pages') or [])
        page_texts += [''] * (max(r[0] for r in rows) - len(page_texts))
        for number, body, _ in rows:
            if body and body.strip():
                page_texts[number - 1] = body
        pages = sum(bool((body or '').strip()) for body in page_texts)
        if total and pages < total:
            stats['partial'] += 1
        shards[year][url] = {
            **old,
            'ocr_content': '\n\n'.join(body for body in page_texts if body and body.strip()),
            'pages': page_texts,
            'method': '+'.join(sorted(methods)),
            'total_pages': str(total or ''),
            'pages_indexed': str(pages),
            'indexed_at': now,
            'source': 'offline_index',
        }
        stats['updated' if old else 'added'] += 1
        changed.add(year)
    for year in sorted(changed):
        path = data / f'index-{year}.json'
        path.write_text(json.dumps(shards[year], ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
        log(f'  wrote {path.name} ({len(shards[year])} records)')
    return stats


def summary(db: sqlite3.Connection) -> dict:
    one = lambda sql: db.execute(sql).fetchone()[0]  # noqa: E731
    return dict(
        documents=one('select count(*) from documents'),
        hindi=one("select count(*) from documents where lang='hi'"),
        with_metadata=one('select count(*) from documents where subject is not null'),
        pages=one('select count(*) from pages'),
        text_pages=one("select count(*) from pages where method='text'"),
        ocr_pages=one("select count(*) from pages where method like 'ocr%'"),
        ocr_queued=one('select count(*) from ocr_queue'),
        ocr_skipped_beyond_limit=one('select coalesce(sum(ocr_skipped),0) from documents'),
        errors=one('select count(*) from documents where error is not null'),
    )
