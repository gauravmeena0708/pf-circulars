"""Score ranked source identities and physical pages without invoking a model."""

import argparse
import json
from pathlib import Path

BASE = Path(__file__).parent


def matches(expected, hit):
    # Prefer a curated ID. Full URLs allow the same original through the hybrid route.
    return any(expected.get(field) and expected[field] == hit.get(field) for field in ("doc", "url", "file"))


def score(case, result):
    hits = result["hits"][:5]
    expected = case["expected"]
    if not expected:
        return {"abstained": not hits}

    def rank(test):
        return next((i for i, hit in enumerate(hits, 1) if any(test(e, hit) for e in expected)), None)

    doc = rank(matches)
    out = {"doc1": doc == 1, "doc5": bool(doc), "rr": 1 / doc if doc else 0}
    if all(e.get("page") for e in expected):

        def exact(e, h):
            return matches(e, h) and h.get("page") in (e["page"], *e.get("alternative_pages", []))

        page = rank(exact)
        out.update(page1=page == 1, page5=bool(page), all_pages5=all(any(exact(e, h) for h in hits) for e in expected))
    return out


def category(case):
    prefix = case["id"].split("/")[0]
    return prefix if prefix in ("legacy", "statute", "hindi", "unsupported") else "policy"


def evaluate(cases, results):
    rows = {r["id"]: r for r in results}
    if (
        len(rows) != len(results)
        or len({c['id'] for c in cases}) != len(cases)
        or {c['id'] for c in cases} != rows.keys()
    ):
        raise ValueError("Duplicate, unexpected or missing case IDs")
    groups = {}
    for case in cases:
        r = rows[case['id']]
        if any(case[k] != r[k] for k in ("question", "as_of")):
            raise ValueError("Case changed: " + case['id'])
        metrics = score(case, r)
        for key in ["overall", category(case), "group/" + case['group']]:
            for metric, value in metrics.items():
                cell = groups.setdefault(key, {}).setdefault(metric, {"sum": 0, "n": 0})
                cell["sum"] += value
                cell["n"] += 1
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    cases = json.loads((BASE / "questions.json").read_bytes())
    results = [json.loads(line) for p in args.inputs for line in p.read_text("utf8").splitlines()]
    groups = evaluate(cases, results)
    if args.out:
        args.out.write_text(json.dumps(groups, indent=2, sort_keys=True) + "\n", encoding="utf8")
    for group, metrics in groups.items():
        if not group.startswith("group/"):
            print(group, " ".join(f"{key}={val['sum'] / val['n']:.1%} ({val['n']})" for key, val in metrics.items()))


if __name__ == "__main__":
    main()
