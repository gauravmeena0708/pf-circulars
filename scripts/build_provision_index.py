"""Find where circulars cite a provision of the EPF Act, the EPF, Pension or EDLI Scheme, or the Social Security Code.

Reads the search index's passages (vector_store/data_index/faiss_index.passages.db, which needs `git lfs pull`) and
the circular catalogue, and writes archive/data/provisions.json for the Pages "Provisions" view. The output is
committed, because the Pages workflow checks out without LFS. Rebuild after the index changes:

    python -m scripts.build_provision_index

A citation is kept only when it is unmistakable: the passage names the instrument next to the number ("para 68L of
the EPF Scheme, 1952", "section 7A of the Act"), or the number is one only the EPF law uses (68L, 26A, 7A, 14B, 7Q)
and nothing nearby names another law. A bare "para 4" is usually the circular's own paragraph and is left out.
When the instrument comes from generic words ("the Act", "the Scheme"), it is marked inferred. Citing a provision
is not changing it: the page says so, and only the curated histories record checked changes.
"""

import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
PASSAGES = ROOT / 'vector_store/data_index/faiss_index.passages.db'
OUTPUT = ROOT / 'archive/data/provisions.json'
SNIPPET = 110  # characters each side of the citation

INSTRUMENTS = {
    'epf_act': 'EPF & MP Act, 1952',
    'epf_scheme': 'EPF Scheme, 1952',
    'eps': 'Employees’ Pension Scheme, 1995',
    'edli': 'EDLI Scheme, 1976',
    'epf_scheme_2026': 'EPF Scheme, 2026',
    'eps_2026': 'Employees’ Pension Scheme, 2026',
    'edli_2026': 'EDLI Scheme, 2026',
    'code_ss': 'Code on Social Security, 2020',
}
KIND = {'epf_act': 'section', 'code_ss': 'section'}  # everything else is a paragraph

# '7A', '14 -B' and '7 A' are one number; the letters are capitals even where the keyword is matched in any case.
NUMBER = r'(\d{1,3}(?-i:[A-Z]{1,2}\b|\s?-\s?[A-Z]{1,2}\b|\s[A-Z]{1,2}\b)?)((?:\s?\([0-9a-zA-Z]{1,4}\))*)'
PARA = re.compile(r'\b(?:para(?:graph)?s?\.?|पैरा)\s*' + NUMBER, re.I)
SECTION = re.compile(r'\b(?:section|sec\.|u/s\.?|धारा)\s*' + NUMBER, re.I)
# Words that tie a number to an instrument, read just after the number (and a little before it).
EPF_ACT = re.compile(
    r"provident\s+funds?\s+and\s+misc|epf\s*&\s*mp|epf\s*and\s*mp|ep\s*f\s*&\s*m\.?\s*p|"
    r'(?:the|said|this)\s+act\b|of\s+the\s+act|act,?\s+1952',
    re.I,
)
CODE = re.compile(r'code\s+on\s+social\s+security|the\s+code\b|said\s+code|ss\s+code', re.I)
OTHER_LAW = re.compile(
    r'income[\s-]*tax|indian\s+penal|\bipc\b|cr\.?\s*p\.?\s*c|criminal\s+procedure|civil\s+procedure|\bcpc\b|'
    r'companies\s+act|right\s+to\s+information|\brti\b|industrial\s+disputes|gratuity\s+act|limitation\s+act|'
    r'insolvency|\bibc\b|cgst|\bgst\b|arbitration|negotiable\s+instruments|constitution|evidence\s+act|'
    r'general\s+clauses|official\s+languages?\s+act|contract\s+act|factories\s+act|esi\s+act|state\s+insurance|'
    r'bonus\s+act|wages\s+act|ccs|fundamental\s+rules|\bfr\b|\bsr\b|recovery\s+of\s+debts|sarfaesi|'
    r'information\s+technology|it\s+act|aadhaar\s+act|prevention\s+of\s+corruption|banking\s+regulation',
    re.I,
)
# The passage names an EPF law somewhere: generic "the Act" / "the Scheme" in it then means that law.
EPF_NAMED = re.compile(
    r"provident\s+funds?\s+and\s+misc|epf\s*(?:&|and)\s*m\.?\s*p|act,?\s+1952|provident\s+funds?\s+scheme|"
    r"pension\s+scheme,?\s+(?:1995|2026)|insurance\s+scheme,?\s+(?:1976|2026)|\bepfs\b",
    re.I,
)
# Information officers and appeals: "the said Act" there is the Right to Information Act.
RTI_WORDS = re.compile(
    r'information\s+officer|\bc?pio\b|first\s+appellate|appellate\s+authority|\brti\b|transfer(?:red)?\s+(?:the\s+)?'
    r'application|(?:supply|furnish(?:ing)?)\s+(?:of\s+|the\s+)?information|information\s+sought',
    re.I,
)
OTHER_SCHEME_NAMES = re.compile(
    r'macp|acp\s+scheme|employment[\s-]*linked|\beli\b|abry|atma\s*nirbhar|pmrpy|rojgar|rozgar|yojana|pmgky|'
    r'garib\s+kalyan|\bnps\b|national\s+pension|\bgpf\b|cghs|voluntary\s+retirement|incentive\s+scheme',
    re.I,
)
SCHEME_YEAR = re.compile(r'scheme,?\s+((?:19|20)\d\d)', re.I)
EPF_YEARS = {'1952', '1976', '1995', '2026'}


class _OtherScheme:
    """A scheme other than the EPF, Pension and EDLI Schemes: named, or dated in a year none of them has."""

    @staticmethod
    def search(text):
        return OTHER_SCHEME_NAMES.search(text) or any(y not in EPF_YEARS for y in SCHEME_YEAR.findall(text))


OTHER_SCHEME = _OtherScheme()
PENSION = re.compile(r'pension\s+scheme|\beps\b|e\.p\.s', re.I)
EDLI = re.compile(r'insurance\s+scheme|\bedli', re.I)
EPF_SCHEME = re.compile(r'provident\s+funds?\s+schemes?|\bepfs\b|epf\s+schemes?|e\.\s?p\.\s?f\.?\s+schemes?', re.I)
# Further numbers in a list: "paras 68H, 68J, 68K and 68L of the Scheme" cite each of them.
MORE = re.compile(r'\s*(?:,|&|/|\band\b|\bor\b)\s*(\d{1,3}(?-i:[A-Z]{1,2}\b)?)((?:\s?\([0-9a-zA-Z]{1,4}\))*)', re.I)
SCHEME = re.compile(r'(?:the|said|this)\s+scheme\b|\bscheme,?\s+(?:1952|1976|1995|2026)', re.I)
YEAR_2026 = re.compile(r'scheme,?\s+2026|2026\s+scheme', re.I)
# Numbers only the EPF law uses, accepted without naming the instrument when no other law is near.
ACT_LETTERS = re.compile(r'^(?:7[A-Q]|8[A-G]|14(?:A|AA|AB|AC|B|C)|16A|17(?:A|AA|B)|5D|5E|6A|6C|2A)$')
SCHEME_LETTERS = re.compile(r'^(?:26[AB]|27AA|27A|28A|29A|30A|32A|38A|43A|60A|68[A-Z]{1,2}|69A|72A|76A|78A|79A|80A)$')


def classify(text, start, end, number):
    """(instrument id, inferred) for a citation at text[start:end], or None to leave it out."""
    after = text[end : end + 90]
    before = text[max(0, start - 45) : start]
    near = before + ' ' + after
    return near, after


def before_text(text, start):
    return text[max(0, start - 45) : start]


def section_instrument(text, start, end, number):
    near, after = classify(text, start, end, number)
    if OTHER_LAW.search(near):
        return None
    if re.search(r'repealed\s+act', after, re.I):
        # The Code calls the EPF Act it replaced "the Repealed Act".
        return 'epf_act', False
    if re.search(r'penalt', before_text(text, start), re.I) and number == '20':
        return None  # "penalties under section 20 of the said Act": the Right to Information Act
    if CODE.search(after) and not EPF_ACT.search(after):
        return 'code_ss', not re.search(r'code\s+on\s+social\s+security', near, re.I)
    named = re.search(r'provident\s+funds?\s+and\s+misc|epf\s*(?:&|and)\s*m\.?\s*p|act,?\s+1952', near, re.I)
    if named:
        return 'epf_act', False
    # "the Act" without its name: only where the passage names the EPF law, or the number is the EPF law's own
    # and nothing in the passage points to another law or to an information request.
    elsewhere = OTHER_LAW.search(text) or RTI_WORDS.search(text)
    if EPF_ACT.search(after) and (EPF_NAMED.search(text) or not elsewhere):
        return 'epf_act', True
    if ACT_LETTERS.match(number) and not elsewhere:
        return 'epf_act', True
    return None


def para_instrument(text, start, end, number):
    near, after = classify(text, start, end, number)
    if OTHER_SCHEME.search(after[:70]):
        return None
    if OTHER_LAW.search(near) and not (EPF_SCHEME.search(after) or PENSION.search(after) or EDLI.search(after)):
        return None
    later = bool(YEAR_2026.search(after))
    for pattern, base in ((PENSION, 'eps'), (EDLI, 'edli'), (EPF_SCHEME, 'epf_scheme')):
        if pattern.search(after):
            return (base + '_2026' if later else base), False
    if SCHEME.search(after):
        if not EPF_NAMED.search(text) or OTHER_SCHEME.search(text):
            return None
        # "the Scheme" alone: the passage's own words decide which one; marked inferred.
        if PENSION.search(text) and not EPF_SCHEME.search(text):
            return ('eps_2026' if later else 'eps'), True
        if EDLI.search(text) and not EPF_SCHEME.search(text):
            return ('edli_2026' if later else 'edli'), True
        return ('epf_scheme_2026' if later else 'epf_scheme'), True
    if (
        SCHEME_LETTERS.match(number)
        and not OTHER_SCHEME.search(text)
        and re.search(r'scheme|withdraw|advance|claim', text, re.I)
    ):
        return 'epf_scheme', True
    return None


def citations(text):
    """[(instrument, number, clause, inferred, start, end)] found in one passage."""
    found = []
    for pattern, decide in ((SECTION, section_instrument), (PARA, para_instrument)):
        for m in pattern.finditer(text):
            number = re.sub(r'[\s-]', '', m.group(1)).upper()
            if not re.match(r'^\d{1,3}[A-Z]{0,2}$', number) or int(re.match(r'\d+', number).group()) == 0:
                continue
            # "sub-para 3 of para 24", "sub-section 2 of section 7": the number is the subdivision's.
            if re.search(r's[ua]b\s*-?\s*$', text[max(0, m.start() - 6) : m.start()], re.I):
                continue
            decided = decide(text, m.start(), m.end(), number)
            if not decided:
                continue
            instrument, inferred = decided
            # The EPF Act has sections 1 to 22 (with lettered ones); the Code has 164.
            limit = {'epf_act': 22, 'code_ss': 164}.get(instrument, 99)
            if int(re.match(r'\d+', number).group()) > limit:
                continue
            clause = re.sub(r'\s+', '', m.group(2) or '')
            found.append((instrument, number, clause, inferred, m.start(), m.end()))
            position = m.end()
            while (more := MORE.match(text, position)) is not None:
                extra = more.group(1).upper()
                if int(re.match(r'\d+', extra).group()) <= limit and extra != number:
                    found.append(
                        (
                            instrument,
                            extra,
                            re.sub(r'\s+', '', more.group(2) or ''),
                            inferred,
                            more.start(1),
                            more.end(),
                        )
                    )
                position = more.end()
    return found


def snippet(text, start, end):
    left = max(0, start - SNIPPET)
    right = min(len(text), end + SNIPPET)
    head = ('…' if left else '') + ' '.join(text[left:start].split())
    tail = ' '.join(text[end:right].split()) + ('…' if right < len(text) else '')
    return [head, ' '.join(text[start:end].split()), tail]


def link_key(url):
    return unquote((url or '').strip()).casefold()


def catalogue(root):
    """{link key: circular record} for every circular, by English and Hindi link.

    Circulars held only by a curated history, at a current EPFO address, are added from its record; Gazette
    notifications and web pages are not circulars and stay out.
    """
    records = {}
    for record in json.loads((root / 'circular-data.json').read_bytes()):
        for field in ('english_pdf_link', 'hindi_pdf_link'):
            if record.get(field):
                records.setdefault(link_key(record[field]), record)
    for path in sorted((root / 'policy_data').glob('*/policy.json')):
        for doc in json.loads(path.read_bytes()).get('documents', []):
            url = doc.get('source_url') or ''
            if (
                not url.lower().endswith('.pdf')
                or 'oldcirculars_notifications' in url.lower()
                or 'gazette' in url.lower()
            ):
                continue
            day = doc.get('issued_on') or ''
            records.setdefault(
                link_key(url),
                {
                    'title': doc.get('title'),
                    'date': '/'.join(day.split('-')[::-1]) if day else None,
                    'circular_no': doc.get('circular_no'),
                    'division': None,
                },
            )
    return records


def curated(root):
    """{link key: [(collection id, document id)]} for the curated histories' sources."""
    found = defaultdict(list)
    for path in sorted((root / 'policy_data').glob('*/sources/*.json')):
        source = json.loads(path.read_bytes())
        for field in ('source_url', 'original_source_url'):
            if source.get(field) and source.get('document_id'):
                found[link_key(source[field])].append((path.parent.parent.name, source['document_id']))
    return found


def iso(day):
    match = re.match(r'(\d{2})/(\d{2})/(\d{4})$', day or '')
    return f'{match[3]}-{match[2]}-{match[1]}' if match else None


def build(passages=PASSAGES, root=ROOT):
    records, histories = catalogue(root), curated(root)
    hits = {}  # (instrument, number, circular key) -> citation
    with sqlite3.connect(f'file:{Path(passages).as_posix()}?mode=ro', uri=True) as db:
        for text, raw in db.execute('select text, metadata from passages order by id'):
            if not re.search(r'para|section|sec\.|u/s|पैरा|धारा', text, re.I):
                continue
            meta = json.loads(raw)
            link = meta.get('english_pdf_link') or meta.get('source_pdf')
            record = records.get(link_key(link))
            if not record:  # statutes, manuals and Gazette notices cite everything; only circulars are listed
                continue
            page = meta.get('page_number') if meta.get('page_provenance') == 'physical_pdf_page' else None
            for instrument, number, clause, inferred, start, end in citations(text):
                key = (instrument, number, link_key(link))
                old = hits.get(key)
                # Keep the clearest example: a named instrument over an inferred one, then a known page.
                rank = (not inferred, page is not None)
                if old and old['rank'] >= rank:
                    if clause and clause not in old['clauses']:
                        old['clauses'].append(clause)
                    continue
                hits[key] = {
                    'rank': rank,
                    'record': record,
                    'link': link,
                    'page': page if isinstance(page, int) else None,
                    'inferred': inferred,
                    'clauses': sorted({clause} - {''} | set(old['clauses'] if old else [])),
                    'snippet': snippet(text, start, end),
                }
    circulars, index, provisions = [], {}, defaultdict(list)
    for (instrument, number, key), hit in sorted(hits.items()):
        if key not in index:
            record = hit['record']
            index[key] = len(circulars)
            circulars.append(
                {
                    'title': ' '.join((record.get('title') or '').split()),
                    'date': iso(record.get('date')),
                    'number': record.get('circular_no') or None,
                    'division': record.get('division') or None,
                    'link': hit['link'],
                    'collections': sorted({c for c, _ in histories.get(key, [])}),
                }
            )
        provisions[(instrument, number)].append(
            {
                'c': index[key],
                'page': hit['page'],
                'inferred': hit['inferred'],
                'clauses': hit['clauses'],
                'snippet': hit['snippet'],
            }
        )

    def order(number):
        digits = re.match(r'\d+', number).group()
        return int(digits), number[len(digits) :]

    out = []
    for (instrument, number), cites in sorted(provisions.items(), key=lambda kv: (kv[0][0], order(kv[0][1]))):
        cites.sort(key=lambda c: (circulars[c['c']]['date'] or '', c['c']))
        out.append(
            {
                'id': f'{instrument}:{number}',
                'instrument': instrument,
                'kind': KIND.get(instrument, 'para'),
                'number': number,
                'citations': cites,
            }
        )
    registry = root / 'policy_data/registry.json'
    labels = {e['id']: e.get('label') or e['id'] for e in json.loads(registry.read_bytes()).get('policies', [])}
    used = sorted({c for circular in circulars for c in circular['collections']})
    return {
        'schema_version': 1,
        'collections': {c: labels.get(c, c) for c in used},
        'instruments': [{'id': k, 'label': v, 'kind': KIND.get(k, 'para')} for k, v in INSTRUMENTS.items()],
        'circulars': circulars,
        'provisions': out,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--passages', type=Path, default=PASSAGES)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    data = build(args.passages)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    cites = sum(len(p['citations']) for p in data['provisions'])
    print(
        f"{len(data['provisions'])} provisions, {cites} citations in {len(data['circulars'])} circulars; "
        f'{args.output.stat().st_size / 1e6:.1f} MB'
    )


if __name__ == '__main__':
    main()
