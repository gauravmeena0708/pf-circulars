"""Propose multi-document benchmark items from the curated policy histories.

Every source-checked relationship in policy_data links two circulars with a quote checked on the page. That gives a
verified *evidence set* (both circulars, with pages) and, for "supersedes", a document that must not be cited as current.
It does not give a natural question or an answer: the seed question below is a template that a reviewer rewrites in
plain language without naming the circulars, and the expected answer stays empty until a person writes it from the
pages. Items are written with verification "candidate".

    python research/recursive_retrieval/benchmark/make_candidates.py --out <file.jsonl>
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from epfo.policy_registry import registered_policies  # noqa: E402

TYPES = {"supersedes": "supersession", "partially_modifies": "amendment", "clarifies": "multi_document"}


def _source_url(policy_dir, document):
    path = policy_dir / (document.get("source_file") or "missing")
    if path.is_file():
        return json.loads(path.read_bytes()).get("source_url")
    return document.get("source_url")


def _evidence(policy_dir, document, page):
    item = {"doc": document["id"], "issued_on": document["issued_on"]}
    url = _source_url(policy_dir, document)
    if url:
        item["url"] = url
    if page:
        item["page"] = page
    if document.get("effective_from"):
        item["effective_from"] = document["effective_from"]
    return item


def candidates():
    for entry in registered_policies():
        path = Path(entry.path)
        policy_dir = path.parent if path.suffix == ".json" else path
        policy = json.loads((policy_dir / "policy.json").read_bytes())
        documents = {d["id"]: d for d in policy["documents"]}
        for rel in policy.get("relationships", []):
            if rel.get("verification") != "source_checked" or rel["type"] not in TYPES:
                continue
            source, target = documents.get(rel["source"]), documents.get(rel["target"])
            if not source or not target:
                continue
            source_page = (rel.get("evidence") or {}).get("page_number")
            target_page = (target.get("subject_evidence") or {}).get("page_number")
            required = [_evidence(policy_dir, source, source_page)]
            superseded = []
            if rel["type"] == "supersedes":
                superseded.append(_evidence(policy_dir, target, target_page))
            else:
                # An amendment or clarification is only understood together with the instruction it changes.
                required.append(_evidence(policy_dir, target, target_page))
            yield {
                "id": f"{entry.id}/{rel['id']}"[:200],
                "question": (
                    f"[SEED, rewrite without naming circulars] As of {source['issued_on']}, what is the current "
                    f"instruction on: {target['title'][:160]}?"
                ),
                "language": "en",
                "category": TYPES[rel["type"]],
                "as_of": source["issued_on"],
                "expected_answer": None,
                "required_evidence": required,
                "superseded_evidence": superseded,
                "dependencies": [{"from": rel["source"], "to": rel["target"], "type": rel["type"]}],
                "source_of_item": f"curated_relationship:{entry.id}/{rel['id']}",
                "verification": "candidate",
                "verified_by": None,
                "notes": f"Relationship scope: {rel.get('scope', '')} Quote: {(rel.get('evidence') or {}).get('quote', '')[:300]}",
            }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    items = list(candidates())
    with args.out.open("w", encoding="utf8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    by_category = {}
    for item in items:
        by_category[item["category"]] = by_category.get(item["category"], 0) + 1
    print(f"Wrote {len(items)} candidates to {args.out}: {by_category}", file=sys.stderr)


if __name__ == "__main__":
    main()
