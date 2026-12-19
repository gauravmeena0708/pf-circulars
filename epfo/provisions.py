"""Resolve explicit statutory citations to headings in the local passage store.

An extracted provision is a source location, not a consolidated statement of law.
"""

import json
import os
import re
import sqlite3
from contextlib import closing
from datetime import date
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "vector_store/data_index/faiss_index.passages.db"
FILES = {
    ("code", 2020): "code_on_social_security_2020.pdf",
    ("epf", 2026): "epf_scheme_2026_gsr525_gazette.pdf",
    ("eps", 2026): "eps_scheme_2026_gsr527_gazette.pdf",
    ("edli", 2026): "edli_scheme_2026_gsr526_gazette.pdf",
    ("act", 1952): "EPF_and_MP_Act_1952.pdf",
    ("epf", 1952): "EPF_Scheme_1952.pdf",
    ("eps", 1995): "Employees_Pension_Scheme_1995.pdf",
    ("edli", 1976): "Employees_Deposit_Linked_Insurance_Scheme_1976.pdf",
}
# Bounds for the printed numbered provisions in the four specific editions.
LAST = {("code", 2020): 164, ("epf", 2026): 59, ("eps", 2026): 36, ("edli", 2026): 31}
NAMES = {
    "code": r"code on social security|social security code|coss|सामाजिक सुरक्षा संहिता",
    "act": r"epf(?: & mp)? act|ईपीएफ अधिनियम",
    "epf": r"epf(?: scheme)?|employees['’]? provident funds scheme|ईपीएफ(?: योजना)?",
    "eps": r"eps(?: scheme)?|employees['’]? pension scheme|ईपीएस(?: योजना)?",
    "edli": r"edli(?: scheme)?|employees['’]? deposit[- ]linked insurance scheme|ईडीएलआई(?: योजना)?",
}
CITATION = re.compile(
    r"(?<!\w)(section|sec|u/s|paragraph|para|धारा|पैरा|अनुच्छेद)\.?\s*(?:no\.?\s*)?(\d{1,3}(?:-?[a-z]{1,3})?)(?!\w)", re.I
)
OTHER = re.compile(
    r"\b(?:circulars?|notifications?|amend\w*|corrig\w*|supersed\w*|current\w*|latest|compare|comparison|versus|vs|draft|history)\b|परिपत्र|संशोधन|वर्तमान|तुलना",
    re.I,
)
HEADING = re.compile(r"(?m)^(?:EPF Scheme 1952: )?[ \t]*(?:\d*\[)?(\d{1,3}(?:-?[A-Z]{1,3})?)\.\s*(?=[A-Za-z])")


def parse(query):
    question = " ".join(query.split())
    refs = list(CITATION.finditer(question))
    if len(refs) != 1 or OTHER.search(question) or re.search(r"\b(?:19|20)\d\d\b.*\b(?:19|20)\d\d\b", question):
        return None
    ref = refs[0]
    if re.match(r"\s*(?:,|/|&|and|or|to|और|से|-)\s*\d", question[ref.end() :], re.I):
        return None
    matches = [
        (law, year) for law, year in FILES if re.search(rf"(?<!\w)(?:{NAMES[law]})[ ,\-]+{year}(?!\d)", question, re.I)
    ]
    if len(matches) != 1:
        return None
    law, year = matches[0]
    is_section = ref[1].lower() in ("section", "sec", "u/s", "धारा")
    if is_section != (law in ("code", "act")):
        return None
    return law, year, ref[2].upper().replace("-", "")


def headings(text, code):
    for match in HEADING.finditer(text):
        tail = text[match.end() : match.end() + 180]
        # The Code begins with an arrangement of sections. Require a body delimiter.
        if code and not re.search(r"\.\s*(?:[-—–−]|\(1\))", tail):
            continue
        yield match[1].replace("-", ""), match.start()


@lru_cache(maxsize=2)
def documents(path, stamp):
    result = {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        for text, raw in db.execute(
            "SELECT text,metadata FROM passages WHERE json_extract(metadata,'$.serial_no') IN ('STATUTE','MANUAL') ORDER BY id"
        ):
            meta = json.loads(raw)
            name = meta.get("source_pdf_original_filename")
            if name in FILES.values() and meta.get("language", "en") == "en":
                result.setdefault(name, []).append((text, meta))
    return result


@lru_cache(maxsize=1)
def _eps_anchors():
    edition = json.loads((ROOT / "policy_data/eps_1995_anchors.json").read_bytes())
    # HTML list numbers were lost during the original manual import. Only
    # use paragraph openings which still match the indexed text verbatim
    # apart from punctuation and whitespace.
    patterns = {
        n: r"[^\w\n]*" + r"\W+".join(map(re.escape, a["opening"].split())) + r"\b"
        for n, a in edition["anchors"].items()
    }
    pattern = re.compile("^(?:" + "|".join(f"(?P<p{n}>{expr})" for n, expr in patterns.items()) + ")", re.M)
    return edition, pattern


def _eps_excerpts(rows, number):
    edition, pattern = _eps_anchors()
    entry = edition["anchors"].get(number)
    if not entry:
        return None
    starts = [
        (i, m.start())
        for i, (text, _) in enumerate(rows)
        for m in pattern.finditer(text)
        if m.lastgroup == "p" + number
    ]
    if len(starts) != 1:
        return None
    index, offset = starts[0]
    chunks = []
    for i in range(index, min(index + 5, len(rows))):
        text, metadata = rows[i]
        start = offset if i == index else 0
        end = pattern.search(text, start + 1 if i == index else 0)
        content = text[start : end.start() if end else None].strip()
        if content:
            url = edition["url"] + "#" + entry["fragment"]
            meta = dict(
                metadata,
                title=metadata["title"] + " — " + entry["heading"],
                source_url=url,
                english_pdf_link=url,
                page_provenance="document_only",
                page_number=None,
                statutory_reference=number,
                evidence_status="EPS HTML paragraph excerpt. Amendment history and applicability unverified.",
            )
            chunks.append(dict(text=content, metadata=meta))
        if end:
            break
    return chunks


def excerpts(rows, law, number):
    candidates = []
    for i, (text, _) in enumerate(rows):
        for key, start in headings(text, law == "code"):
            if key == number:
                candidates.append((i, start))
    if not candidates:
        return None
    index, start = candidates[0]
    # Overlapping chunks sometimes repeat the heading with more of the body.
    for i, offset in candidates[1:]:
        if i != index + 1 or rows[i][1].get("page_number") != rows[index][1].get("page_number"):
            break
        if rows[i][0][offset:].startswith(rows[index][0][start:].strip()):
            index, start = i, offset
    chunks = []
    for i in range(index, min(index + 5, len(rows))):
        text, metadata = rows[i]
        if i == index:
            text = text[start:]
        next_heading = next((pos for key, pos in headings(text, law == "code") if key != number), None)
        content = text[:next_heading].strip()
        if content:
            m = dict(
                metadata,
                statutory_reference=number,
                evidence_status="Extracted provision only. Edition currency, amendments and applicability unverified.",
            )
            if m.get("page_provenance") != "physical_pdf_page":
                m.update(page_number=None, page_provenance="document_only")
            chunks.append(dict(text=content, metadata=m))
        if next_heading is not None:
            break
    return chunks


def lookup(ref, cutoff, path, digest=None):
    law, year, number = ref
    pair = law, year
    # The indexed Code is a consolidation dated on its cover.
    if cutoff.year < year or (law == "code" and cutoff < date(2025, 11, 21)):
        return []
    if pair in LAST and number.isdigit() and not 1 <= int(number) <= LAST[pair]:
        return []
    try:
        rows = documents(path.resolve(), path.stat().st_mtime_ns).get(FILES[pair], [])
    except (OSError, sqlite3.Error):
        return None
    if not rows:
        return None
    if pair in LAST:
        if digest is not None and (not digest or rows[0][1].get("sha256") != digest):
            return []
        day, month, issued = map(int, rows[0][1]["date"].split("/"))
        if date(issued, month, day) > cutoff:
            return []
    if pair == ("eps", 1995):
        return _eps_excerpts(rows, number)
    return excerpts(rows, law, number)


COMPARE = re.compile(r"\b(?:compare|comparison|counterpart|corresponding|equivalent)\b|तुलना|समकक्ष", re.I)
PREFIX = {"act": "epf_act", "epf": "epf_scheme", "eps": "eps", "edli": "edli", "code": "coss"}


def node_prefix(pair):
    law, year = pair
    kind = "sec" if law in ("act", "code") else "para"
    return f"{PREFIX[law]}_{year}__{kind}_"


def counterpart(data, ref):
    """Only an unambiguous, reviewed one-to-one topic link can guide search."""
    if data["schema"] != 1:
        return None
    key = node_prefix(ref[:2]) + ref[2].lower()
    links = data["nodes"][key]["drafts"]
    if len(links) != 1 or data["review"]["drafts"][links[0]]["status"] != "topic":
        return None
    link = data["drafts"][links[0]]
    left, right = link["from"], link["to"]
    if len(left) != 1 or len(right) != 1 or key not in (left[0], right[0]):
        return None
    target = right[0] if key == left[0] else left[0]
    for pair in FILES:
        if (pair in LAST) == (ref[:2] in LAST):
            continue
        match = re.fullmatch(node_prefix(pair) + r"(\d{1,3}[a-z]{0,3})", target)
        if match:
            return *pair, match[1].upper()
    return None


def compare(filename, ref, cutoff, path):
    try:
        data = json.loads(Path(filename).read_bytes())
        other = counterpart(data, ref)
        if not other:
            return []
        sides = []
        for item in (ref, other):
            instrument = node_prefix(item[:2]).split("__")[0]
            digest = data["instruments"][instrument]["sha256"]
            if not digest:
                return []
            chunks = lookup(item, cutoff, path, digest)
            if not chunks:
                return []
            for chunk in chunks:
                chunk["metadata"]["evidence_status"] = (
                    "Topic comparison only. Legal equivalence, amendment history and applicability unverified."
                )
            sides.append(chunks)
        first, second = sides
        return [first[0], second[0], *first[1:3], *second[1:2]]
    except (KeyError, IndexError, TypeError, ValueError, OSError):
        return []


def find(query, cutoff, path=STORE):
    """None leaves ordinary routing alone. [] means no evidence for this citation."""
    if COMPARE.search(query):
        filename = os.getenv("EPFO_CROSSWALK_FILE")
        ref = parse(COMPARE.sub(" ", query))
        return compare(filename, ref, cutoff, path) if filename and ref else None
    ref = parse(query)
    return lookup(ref, cutoff, path) if ref else None
