"""Circulars linked to the accounting manuals that a later curated circular changes.

The manuals' links (``archive/data/map/links.json``, built in pf-manuals) cite circulars by catalogue
id; the curated histories record checked relationships between their own document ids. A manual
circular is matched to a curated document only when both the issue date and a number of three or more
digits (not a year) in its reference agree, and only ``source_checked`` supersessions and partial modifications are
reported. The map page shows them as "a later circular records a change; check both", never as a
statement that the manual paragraph is wrong.
"""

import json
import re
from pathlib import Path

from epfo.policy_registry import registered_policies

ROOT = Path(__file__).resolve().parents[1]
CHANGES = ("supersedes", "partially_modifies")


def _numbers(text):
    """Numbers of three or more digits, without years (references such as 2016-17/2017-18 share those)."""
    return {n for n in re.findall(r"\d{3,}", text or "") if not (len(n) == 4 and 1950 <= int(n) <= 2099)}


def later_changes(manual_circulars, policies):
    """{manual circular id: [later change, ...]} for each matched circular with a checked change."""
    by_date = {}
    for policy in policies:
        for doc in policy["documents"]:
            by_date.setdefault(doc["issued_on"], []).append((policy, doc))
    found = {}
    for cid, circular in manual_circulars.items():
        refs = _numbers(circular.get("ref_no"))
        for policy, doc in by_date.get(circular.get("date_iso"), []):
            if not refs & _numbers(doc.get("circular_no")):
                continue
            documents = {d["id"]: d for d in policy["documents"]}
            for rel in policy.get("relationships", []):
                if rel["target"] != doc["id"] or rel["type"] not in CHANGES:
                    continue
                if rel.get("verification") != "source_checked" or rel["source"] not in documents:
                    continue
                later = documents[rel["source"]]
                found.setdefault(cid, []).append(
                    {
                        "type": rel["type"],
                        "issued_on": later["issued_on"],
                        "title": later["title"],
                        "scope": rel.get("scope", ""),
                        "policy": policy["id"],
                        "document": later["id"],
                        "matched_document": doc["id"],
                    }
                )
    for cid, items in found.items():
        # Two collections can hold the same circular and relationship; report it once.
        unique = {}
        for item in items:
            unique.setdefault((item["type"], item["issued_on"], item["title"]), item)
        found[cid] = sorted(unique.values(), key=lambda item: (item["issued_on"], item["document"]))
    return found


def build(output, links_file=ROOT / "archive/data/map/links.json"):
    manual = json.loads(Path(links_file).read_bytes())["circulars"]
    policies = []
    for entry in registered_policies():
        data = json.loads(entry.path.read_bytes())
        policies.append({**data, "id": entry.id})
    result = later_changes(manual, policies)
    Path(output).write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf8")
    return result
