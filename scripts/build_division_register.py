"""Write the division register for the Pages site: every policy a division keeps, with its first and latest circular.

Reads policy_data/division_catalog.json (built by scripts/build_division_catalog.py from the division inventories in
docs/division_policies/) and writes one JSON file. Dates come from the row itself: the dates written in its circulars
and status cells, and its span of years. A linked collection is not used for dates, because a collection often covers
more than the row. Each date keeps its precision (day, month or year), and nothing here calls a policy out of date:
the page reports how long ago the latest circular found was issued.

    python -m scripts.build_division_register --output _site/data/divisions.json
"""

import argparse
import json
import re
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / 'policy_data/division_catalog.json'
REPOSITORY = 'https://github.com/gauravmeena0708/pf-circulars/blob/main/'
MONTHS = {m: i for i, m in enumerate('jan feb mar apr may jun jul aug sep oct nov dec'.split(), 1)}
ISO = re.compile(r'\b((?:19|20)\d\d)-(\d\d)-(\d\d)\b')
DAY_MONTH_YEAR = re.compile(r'\b(\d{1,2})\s+([A-Z][a-z]{2})[a-z]*\.?,?\s+((?:19|20)\d\d)\b')
MONTH_YEAR = re.compile(r'\b([A-Z][a-z]{2})[a-z]*\.?\s+((?:19|20)\d\d)\b')
DOTTED = re.compile(r'\b(\d{1,2})[./](\d{1,2})[./]((?:19|20)\d\d)\b')
# Column names differ between divisions; these are the cells the register reads.
TOPIC = ('Policy / topic', 'Circular')
CIRCULARS = ('Key circulars', 'Circulars and span', 'Circulars (approx.) and span', 'Span', 'Date')
STATUS = ('Status', 'Status stated')
NOTE = ('Evidence', 'Evidence / note', 'Note', 'Latest circular', 'Repo collection')


def plain(text):
    """Markdown cell text without emphasis or code marks."""
    return re.sub(r'\s+', ' ', re.sub(r'[*`]', '', text or '')).strip()


def found_dates(text):
    """[(iso date, precision)] for the dates written in a cell; precision is 'day', 'month' or 'year'."""
    text = plain(text)
    out, taken = [], []

    def keep(match, value, precision):
        taken.append(match.span())
        out.append((value, precision))

    def free(match):
        start, end = match.span()
        return all(end <= a or start >= b for a, b in taken)

    for m in ISO.finditer(text):
        keep(m, m.group(0), 'day')
    for m in DOTTED.finditer(text):
        day, month = int(m.group(1)), int(m.group(2))
        if free(m) and 1 <= day <= 31 and 1 <= month <= 12:
            keep(m, f'{m.group(3)}-{month:02d}-{day:02d}', 'day')
    for m in DAY_MONTH_YEAR.finditer(text):
        month = MONTHS.get(m.group(2).lower())
        if free(m) and month and 1 <= int(m.group(1)) <= 31:
            keep(m, f'{m.group(3)}-{month:02d}-{int(m.group(1)):02d}', 'day')
    for m in MONTH_YEAR.finditer(text):
        month = MONTHS.get(m.group(1).lower())
        if free(m) and month:
            keep(m, f'{m.group(2)}-{month:02d}-01', 'month')
    return [d for d in out if '1950' <= d[0][:4] <= str(date.today().year + 1)]


def bounds(cells, span):
    """(first, latest) as {'date', 'precision'} or None, from the cells' dates and the row's span of years."""
    dates = [d for cell in cells for d in found_dates(cell)]
    if span:
        dates += [(f'{span[0]}-01-01', 'year'), (f'{span[1]}-12-31', 'year')]
    if not dates:
        return None, None

    # A precise date wins over a bare year in the same year: '2025-12-11' is the latest, not '2025-12-31'.
    def best(pick):
        year = pick(d[0][:4] for d in dates)
        same = [d for d in dates if d[0][:4] == year]
        precise = [d for d in same if d[1] != 'year'] or same
        value = pick(precise, key=lambda d: d[0])
        return {
            'date': value[0][:4] if value[1] == 'year' else value[0][: 7 if value[1] == 'month' else 10],
            'precision': value[1],
        }

    return best(min), best(max)


def cell(row, columns, names):
    for name in names:
        if name in columns and columns.index(name) < len(row['cells']):
            return row['cells'][columns.index(name)]
    return ''


def unit(heading):
    """'Legal' for the section heading 'Legal (70 circulars, 2015-2026)'; None for an empty heading."""
    name = re.sub(r'\s*\(.*$', '', heading or '').strip()
    return name or None


def register(catalogue, labels):
    divisions, rows = [], []
    for division in catalogue['divisions']:
        divisions.append(
            {
                'id': division['id'],
                'name': division['name'],
                'inventory': REPOSITORY + division['source_file'] if division.get('source_file') else None,
            }
        )
        for section in division['sections']:
            columns = section['columns']
            for row in section['rows']:
                topic = plain(cell(row, columns, TOPIC))
                if not topic:
                    continue
                circulars = cell(row, columns, CIRCULARS)
                status = cell(row, columns, STATUS)
                note = cell(row, columns, NOTE)
                first, latest = bounds(
                    [circulars, status, row['cells'][0] if columns[:1] == ['Date'] else ''], row.get('span')
                )
                rows.append(
                    {
                        'division': division['id'],
                        'unit': unit(section.get('heading')) if division['id'] == 'other_divisions' else None,
                        'topic': topic,
                        'nature': row.get('nature') or 'other',
                        'status_kind': row.get('status_kind') or 'other',
                        'status': plain(status),
                        'circulars': plain(circulars),
                        'note': plain(note),
                        'first': first,
                        'latest': latest,
                        'collections': [{'id': c, 'label': labels.get(c, c)} for c in row.get('collections', [])],
                    }
                )
    return {
        'schema_version': 1,
        'generated_from': 'policy_data/division_catalog.json',
        'natures': catalogue.get('natures', []),
        'divisions': divisions,
        'rows': rows,
    }


def collection_labels():
    labels = {}
    for path in sorted((ROOT / 'policy_data').glob('*/policy.json')):
        policy = json.loads(path.read_bytes())
        labels[path.parent.name] = policy.get('label') or policy.get('title') or path.parent.name
    registry = ROOT / 'policy_data/registry.json'
    if registry.exists():
        for entry in json.loads(registry.read_bytes()).get('policies', []):
            if entry.get('id') and entry.get('label'):
                labels[entry['id']] = entry['label']
    return labels


def build(output):
    data = register(json.loads(CATALOGUE.read_bytes()), collection_labels())
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--output', type=Path, default=ROOT / '_site/data/divisions.json')
    args = parser.parse_args(argv)
    data = build(args.output)
    dated = sum(1 for r in data['rows'] if r['latest'])
    print(f"{len(data['rows'])} policies in {len(data['divisions'])} divisions; {dated} with a latest date")


if __name__ == '__main__':
    main()
