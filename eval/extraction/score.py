"""Compare the pilot readings: measured accuracy on the reference pages, indicators on all pages.

    python -m eval.extraction.score --runs <dir with *.jsonl> --out eval/extraction/results.json

Accuracy is measured only against ``reference.json``. Until a person fills in ``verified_by`` there, the results are
provisional. Indicators (unknown words, words read, time) say nothing about correctness on their own.
"""

import argparse
import json
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
QUOTES = str.maketrans(
    {'\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"', '\u2013': '-', '\u2014': '-', '\u0964': '|'}
)


def normalise(text):
    """Remove what is only markup or typography: Markdown signs, table rules, quote shapes, spacing."""
    text = re.sub(r'<!--.*?-->', ' ', text or '', flags=re.S)
    text = text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    text = re.sub(r'\\([_*#|])', r'\1', text)
    text = re.sub(r'\*\*|^#+\s|^\s*[-*\u2022\u27a2\uf0b7]\s', ' ', text, flags=re.M)
    text = re.sub(r'\|?(?:\s*:?-{3,}:?\s*\|)+', ' ', text)
    text = unicodedata.normalize('NFKC', text).translate(QUOTES).replace('|', ' ')
    text = re.sub('[\u200b-\u200f\ufeff]', '', text)
    return re.sub(r'\s+', ' ', text).strip()


def distance(a, b):
    """Edit distance of two sequences (Myers' bit-vector method, with Python's long integers)."""
    if not a or not b:
        return max(len(a), len(b))
    places = defaultdict(int)
    for i, item in enumerate(a):
        places[item] |= 1 << i
    mask, top = (1 << len(a)) - 1, 1 << (len(a) - 1)
    plus, minus, score = mask, 0, len(a)
    for item in b:
        eq = places.get(item, 0)
        d0 = (((eq & plus) + plus) ^ plus) | eq | minus
        up, down = (minus | ~(d0 | plus)) & mask, plus & d0
        score += bool(up & top) - bool(down & top)
        up = ((up << 1) | 1) & mask
        down = (down << 1) & mask
        plus = (down | ~(d0 | up)) & mask
        minus = up & d0
    return score


def recall(expected, got):
    """Share of the expected words that were read, wherever they stand."""
    a, b = Counter(expected), Counter(got)
    return sum((a & b).values()) / max(1, sum(a.values()))


def squeezed(text):
    return re.sub(r'\s', '', normalise(text)).casefold()


def date_digits_kept(date, text):
    """Whether day, month and year were read, forgiving only a garbled "st", "nd", "rd" or "th" after the day."""
    match = re.fullmatch(r'(\d+)(?:st|nd|rd|th)(\D+)(\d{4})', squeezed(date))
    if not match:
        return squeezed(date) in squeezed(text)
    day, month, year = match.groups()
    return bool(re.search(rf'(?<!\d){day}[^\d]{{0,4}}{re.escape(month)}{year}', squeezed(text)))


def rows_kept(table, text):
    """Share of table rows whose filled cells stand on one line, in order."""
    lines = [squeezed(line) for line in text.splitlines()]
    kept = 0
    for row in table:
        cells = [squeezed(c) for c in row if c.strip(' -')]
        kept += any(re.search('.*?'.join(map(re.escape, cells)), line) for line in lines)
    return kept / len(table)


def order_kept(reference, text):
    """Share of neighbouring reference lines that follow each other in the reading, among the lines found."""
    whole = squeezed(text)
    places = [whole.find(key) for line in reference.splitlines() if len(key := squeezed(line)[:40]) >= 12]
    places = [p for p in places if p >= 0]
    pairs = list(zip(places, places[1:]))
    return sum(a < b for a, b in pairs) / len(pairs) if pairs else None


def score_page(reference, text):
    expected, got = normalise(reference['text']), normalise(text)
    words, read = expected.split(), got.split()
    values = {k: [squeezed(v) in squeezed(text) for v in vs] for k, vs in reference['values'].items()}
    if 'date' in reference['values']:
        values['date_ignoring_ordinal'] = [date_digits_kept(v, text) for v in reference['values']['date']]
    hindi = [w for w in words if re.search('[\u0900-\u097f]{2}', w)]
    out = {
        'word_recall': recall(words, read),
        'values_found': {k: [sum(v), len(v)] for k, v in values.items()},
    }
    if reference['script'] != 'english_part':  # a part of a page has no error rate
        out['cer'] = distance(expected, got) / len(expected)
        out['wer'] = distance(words, read) / len(words)
        out['order_kept'] = order_kept(reference['text'], text)
        if len(hindi) >= 20:
            out['hindi_word_recall'] = recall(hindi, read)
    if reference.get('table'):
        out['table_rows_kept'] = rows_kept(reference['table'], text)
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in out.items()}


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 4) if values else None


def main(argv=None):
    from scripts.audit_corpus import unknown_share

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    references = json.loads((HERE / 'reference.json').read_bytes())
    groups = {d['path']: d['group'] for d in json.loads((HERE / 'sample.json').read_bytes())['documents']}
    known = set((HERE.parents[1] / 'epfo/known_words.txt').read_text(encoding='utf8').lower().split())
    results = {}
    for file in sorted(args.runs.glob('*.jsonl')):
        rows = [json.loads(line) for line in file.read_text(encoding='utf8').splitlines()]
        rows = {(r['path'], r['page']): r for r in rows if r['path'] in groups}
        pages = []
        for ref in references:
            row = rows.get((ref['path'], ref['page']))
            if row:
                pages.append({'path': ref['path'], 'page': ref['page'], 'group': ref['group'], 'script': ref['script']})
                pages[-1].update(score_page(ref, row.get('text', '')))
        values = defaultdict(lambda: [0, 0])
        for p in pages:
            for kind, (found, total) in p['values_found'].items():
                values[kind][0] += found
                values[kind][1] += total
        by_group = defaultdict(list)
        for (path, _), r in rows.items():
            by_group[groups[path]].append(r)
        seconds = sorted(r['seconds'] for r in rows.values())
        measured = ('cer', 'wer', 'word_recall', 'hindi_word_recall', 'order_kept', 'table_rows_kept')
        info = file.with_suffix('.info.json')
        results[file.stem] = {
            'measured': {
                'pages': len(pages),
                **{k: mean([p.get(k) for p in pages]) for k in measured},
                'cer_english': mean([p.get('cer') for p in pages if p['script'] == 'english']),
                'cer_hindi': mean([p.get('cer') for p in pages if p['script'] == 'hindi']),
                'values_found': dict(values),
                'by_page': pages,
            },
            'indicators': {
                'pages': len(rows),
                'failed': sum('error' in r for r in rows.values()),
                'under_80_characters': sum(len(r.get('text', '')) < 80 for r in rows.values()),
                'mean_seconds': mean(seconds),
                'median_seconds': seconds[len(seconds) // 2] if seconds else None,
                'peak_rss_mb': json.loads(info.read_bytes())['peak_rss_mb'] if info.exists() else None,
                'json_kb_per_page': mean([r['json_bytes'] / 1024 for r in rows.values() if 'json_bytes' in r]),
                'unknown_word_share_by_group': {
                    g: mean([unknown_share(normalise(r.get('text', '')), known) for r in rs])
                    for g, rs in sorted(by_group.items())
                },
                'words_by_group': {
                    g: round(statistics.mean(len(normalise(r.get('text', '')).split()) for r in rs))
                    for g, rs in sorted(by_group.items())
                },
            },
        }
    summary = {
        'reference_pages': len(references),
        'reference_pages_verified_by_a_person': sum(bool(r['verified_by']) for r in references),
        'setups': results,
    }
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n')
    for name, r in results.items():
        m, i = r['measured'], r['indicators']
        print(name, {k: v for k, v in m.items() if k != 'by_page'}, '\n   ', {k: i[k] for k in list(i)[:7]})


if __name__ == '__main__':
    main()
