"""Find the circular a question names by its date or number, and the parts of it that matter.

Similarity search can return only the opening lines of a circular (addressees, subject,
references), which tells the model nothing about what the circular says. When a question names
a circular, its best-matching passages are looked up directly. No model is needed.
"""

import json
import logging
import re
import sqlite3
import threading
from collections import Counter, defaultdict
from datetime import date

LOG = logging.getLogger(__name__)
MAX_CIRCULARS = 2
MAX_SOURCES = 3
MAX_CHARACTERS = 3600
MAX_DATES = 6

_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            'january jan',
            'february feb',
            'march mar',
            'april apr',
            'may',
            'june jun',
            'july jul',
            'august aug',
            'september sept sep',
            'october oct',
            'november nov',
            'december dec',
        ),
        1,
    )
    for name in names.split()
}
_MONTH = '(?:' + '|'.join(sorted(_MONTHS, key=len, reverse=True)) + r')\b\.?'
# "12 Feb 2021", "12th February, 2021" and, when the reader is unsure, "12 feb or march 2021".
_DAY_FIRST = re.compile(
    rf'\b(\d{{1,2}})(?:st|nd|rd|th)?[\s.,-]*((?:{_MONTH}(?:\s|,|/|-|or|and)*){{1,3}})(\d{{4}})\b', re.I
)
_MONTH_FIRST = re.compile(rf'\b({_MONTH})\s*(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b', re.I)
_NUMERIC = re.compile(r'\b(\d{1,2})[./-](\d{1,2})[./-](\d{4})\b')
_ISO = re.compile(r'\b(\d{4})-(\d{2})-(\d{2})\b')
# A date alone may be a fact date ("interest up to 31 March 2021"), so a document word is required.
_DOCUMENT_WORD = re.compile(
    r'\b(circulars?|letters?|orders?|notifications?|instructions?|guidelines?|memo(?:randum)?|sop|dated|dt)\b|परिपत्र|आदेश|दिनांक',
    re.I,
)
_STOP = frozenset(
    'a an and any are as at be by can check circular circulars date dated did do does for from give had has have how in '
    'instruction instructions introduced is issued it its letter me no notification of on or order please related say '
    'says show tell that the there this to under was what when where which who whom why with epfo epf member members'
    ' office regarding employees provident fund organisation ministry labour employment government india head'.split()
).union(_MONTHS)


def named_dates(question):
    """Dates written in the question, when it is asking about a document."""
    if not _DOCUMENT_WORD.search(question or ''):
        return []
    found = []
    for day, months, year in _DAY_FIRST.findall(question):
        found += [(year, _MONTHS[m.lower()], day) for m in re.findall(r'[A-Za-z]+', months) if m.lower() in _MONTHS]
    found += [(year, _MONTHS[month.lower().rstrip('.')], day) for month, day, year in _MONTH_FIRST.findall(question)]
    found += [(year, month, day) for day, month, year in _NUMERIC.findall(question)]
    found += _ISO.findall(question)
    dates = []
    for parts in found:
        try:
            value = date(*map(int, parts))
        except ValueError:
            continue
        if value not in dates:
            dates.append(value)
    return dates[:MAX_DATES]


def _compact(value):
    return re.sub(r'[^a-z0-9]', '', str(value or '').casefold())


def _bare_number(circular_no):
    """The number without the "HO No." that only some records start with."""
    return re.sub(r'^(?:ho)?no', '', _compact(circular_no))


def same_number(one, other):
    return bool(_bare_number(one)) and _bare_number(one) == _bare_number(other)


def names_number(question, circular_no):
    """True when the question quotes the circular's number, ignoring spaces, case and punctuation."""
    number = _bare_number(circular_no)
    # Short numbers such as "161" would match unrelated text.
    return len(number) >= 9 and any(c.isdigit() for c in number) and number in _compact(question)


def terms(text):
    """Meaningful words; "approves" and "approved" count as "approve"."""
    found = (t for t in re.findall(r'[a-z0-9ऀ-ॿ]{2,}', (text or '').casefold()) if t not in _STOP)
    return [t.rstrip('sd') if len(t) > 4 else t for t in found]


def rank(question, items, text=lambda item: item['text']):
    """(score, item) pairs, best first: shared question words, rarer words counting for more."""
    wanted = {t for t in terms(question) if not t.isdigit()}
    counted = [(Counter(terms(text(item))), item) for item in items]
    frequency = Counter(t for counts, _ in counted for t in wanted if counts[t])
    scored = [(sum(1 + 1 / frequency[t] for t in wanted if counts[t]), item) for counts, item in counted]
    return sorted(scored, key=lambda pair: -pair[0])


class CircularIndex:
    """Circular dates and numbers of the indexed passages, read once from the passages database."""

    def __init__(self, db_path):
        self._path = str(db_path)
        self._lock = threading.Lock()
        self._by_date = None
        self._numbers = None

    def _connect(self):
        return sqlite3.connect(f'file:{self._path}?mode=ro', uri=True)

    def _load(self):
        from epfo.currency import parse_issue_date

        with self._lock:
            if self._by_date is not None:
                return
            by_date, numbers, parsed = defaultdict(lambda: defaultdict(list)), defaultdict(list), {}
            db = self._connect()
            try:
                rows = db.execute(
                    "select id, json_extract(metadata, '$.date'), json_extract(metadata, '$.circular_no'), "
                    "coalesce(json_extract(metadata, '$.english_pdf_link'), json_extract(metadata, '$.source_pdf')) "
                    'from passages order by id'
                )
                for passage, issued, number, link in rows:
                    if issued not in parsed:
                        parsed[issued] = parse_issue_date(issued)
                    if not parsed[issued]:
                        continue
                    key = (number or link, link)
                    by_date[parsed[issued]][key].append(passage)
                    if number:
                        numbers[number].append((parsed[issued], key))
            finally:
                db.close()
            self._numbers = {number: sorted(set(keys), key=str) for number, keys in numbers.items()}
            self._by_date = {day: dict(circulars) for day, circulars in by_date.items()}

    def _passages(self, ids):
        db = self._connect()
        try:
            marks = ','.join('?' * len(ids))
            rows = db.execute(f'select id, text, metadata from passages where id in ({marks}) order by id', ids)
            return [{'id': i, 'text': text, 'metadata': json.loads(meta)} for i, text, meta in rows]
        finally:
            db.close()

    def find(self, question, cutoff=None):
        """Numbered-source chunks from the circulars the question names, best circular first."""
        dates = named_dates(question)
        if not dates and not re.search(r'\d{3}', question or ''):
            return []
        self._load()
        circulars = {}
        quoted = set()
        for number, keys in self._numbers.items():
            if names_number(question, number):
                for day, key in keys:
                    quoted.add(key)
                    circulars[key] = (day, self._by_date[day][key])
        for day in dates:
            for key, ids in self._by_date.get(day, {}).items():
                circulars.setdefault(key, (day, ids))
        candidates = []
        for key, (day, ids) in circulars.items():
            if cutoff and day > cutoff:
                continue
            passages = self._passages(ids[:400])
            title = passages[0]['metadata'].get('title') or ''
            ranked = rank(question, passages)
            together = len(set(terms(question)) & set(terms(title + ' ' + ' '.join(p['text'] for p in passages))))
            # Several unrelated circulars share most dates; require a real overlap with the question.
            if key in quoted or together >= 2:
                candidates.append((key in quoted, together, ranked))
        candidates.sort(key=lambda c: (not c[0], -c[1]))
        # A second circular that only shares the date adds noise, not evidence.
        candidates = [c for c in candidates if c[0] or c[1] >= 0.7 * candidates[0][1]]
        chunks, seen = [], set()
        for _, _, ranked in candidates:
            number = _bare_number(ranked[0][1]['metadata'].get('circular_no'))
            # The same circular can be indexed from two files; use the better match only.
            if number and number in seen:
                continue
            seen.add(number)
            chunks += _excerpts(ranked)
            if len(seen) >= MAX_CIRCULARS:
                break
        return chunks


def _excerpts(ranked):
    """Join neighbouring passages of one circular around its best matches, within the size limit."""
    by_id = {p['id']: p for _, p in ranked}
    chosen, used = set(), 0
    for _, passage in ranked:
        # The passage after a match usually finishes the list or sentence it starts.
        for number in (passage['id'], passage['id'] + 1):
            extra = by_id.get(number)
            if extra and number not in chosen and used + len(extra['text']) <= MAX_CHARACTERS:
                chosen.add(number)
                used += len(extra['text'])
    runs = []
    for number in sorted(chosen):
        page = by_id[number]['metadata'].get('page_number')
        if runs and number == runs[-1][-1] + 1 and page == by_id[runs[-1][-1]]['metadata'].get('page_number'):
            runs[-1].append(number)
        else:
            runs.append([number])
    scores = {p['id']: score for score, p in ranked}
    runs.sort(key=lambda run: -max(scores[i] for i in run))
    chunks = []
    for run in runs[:MAX_SOURCES]:
        meta = {**by_id[run[0]]['metadata'], 'named_in_question': True}
        if meta.get('page_provenance') != 'physical_pdf_page':
            meta.update(page_number=None, page_provenance='document_only')
        chunks.append({'text': '\n'.join(by_id[i]['text'] for i in run), 'metadata': meta})
    return chunks


def add_named(chunks, named):
    """Put named-circular excerpts first and drop similarity hits they already contain."""
    if not named:
        return chunks
    texts = [c['text'] for c in named]
    return named + [c for c in chunks if not any(c.get('text', '').strip() in text for text in texts)]
