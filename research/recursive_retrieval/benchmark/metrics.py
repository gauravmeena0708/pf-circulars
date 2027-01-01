"""Retrieval metrics for the EPFO benchmark (no models, no network).

A run is a ranked list of hits per question; each hit has a ``doc`` id and optionally a ``page``.
An expected evidence item matches a hit with the same doc (or the same full source URL) and, when the item names a
page, the same page.
Ranks are counted per distinct (doc, page) so repeated chunks of one page do not crowd the list.
"""

import math


def _key(item, use_page):
    return (item["doc"], item.get("page") if use_page else None)


def dedupe(hits, use_page=True):
    seen, out = set(), []
    for hit in hits:
        key = _key(hit, use_page)
        if key not in seen:
            seen.add(key)
            out.append(hit)
    return out


def _same_document(expected, hit):
    # A curated id or the full source URL identifies the same original through either route.
    return expected["doc"] == hit.get("doc") or bool(expected.get("url") and expected["url"] == hit.get("url"))


def _matches(expected, hit, use_page):
    if not _same_document(expected, hit):
        return False
    return not use_page or expected.get("page") is None or expected.get("page") == hit.get("page")


def first_rank(expected_items, hits, use_page=True):
    """1-based rank of the first hit matching any expected item, or None."""
    for rank, hit in enumerate(dedupe(hits, use_page), 1):
        if any(_matches(e, hit, use_page) for e in expected_items):
            return rank
    return None


def recall_at_k(expected_items, hits, k, use_page=True):
    """Share of expected items found in the top k."""
    if not expected_items:
        return None
    top = dedupe(hits, use_page)[:k]
    found = sum(any(_matches(e, h, use_page) for h in top) for e in expected_items)
    return found / len(expected_items)


def complete_set_at_k(expected_items, hits, k, alternatives=(), use_page=True):
    """1 if every item of the required set, or of any alternative set, is in the top k."""
    for items in (expected_items, *alternatives):
        if items and recall_at_k(items, hits, k, use_page) == 1.0:
            return 1
    return 0


def precision_at_k(expected_items, hits, k, use_page=True):
    top = dedupe(hits, use_page)[:k]
    if not top:
        return 0.0
    return sum(any(_matches(e, h, use_page) for e in expected_items) for h in top) / len(top)


def mrr_at_k(expected_items, hits, k, use_page=True):
    rank = first_rank(expected_items, hits, use_page)
    return 1.0 / rank if rank and rank <= k else 0.0


def ndcg_at_k(expected_items, hits, k, use_page=True):
    """Binary-relevance nDCG; each expected item counts once."""
    top = dedupe(hits, use_page)[:k]
    credited, dcg = set(), 0.0
    for rank, hit in enumerate(top, 1):
        for i, e in enumerate(expected_items):
            if i not in credited and _matches(e, hit, use_page):
                credited.add(i)
                dcg += 1.0 / math.log2(rank + 1)
                break
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(k, len(expected_items)) + 1))
    return dcg / ideal if ideal else 0.0


def superseded_rate_at_k(superseded_items, required_items, hits, k, use_page=False):
    """1 if a superseded document is in the top k while none of the required documents ranks above it."""
    if not superseded_items:
        return None
    old = first_rank(superseded_items, hits[: k * 10], use_page)
    if old is None or old > k:
        return 0
    new = first_rank(required_items, hits[: k * 10], use_page)
    return int(new is None or new > old)


def score_item(item, hits, ks=(5, 10, 20)):
    required = item.get("required_evidence", [])
    alternatives = item.get("alternative_evidence_sets", [])
    row = {"id": item["id"], "category": item["category"]}
    if not required:
        # Unanswerable: success means returning nothing above the system's own threshold.
        row["empty"] = int(not hits)
        return row
    for k in ks:
        row[f"doc_recall@{k}"] = recall_at_k(required, hits, k, use_page=False)
        row[f"page_recall@{k}"] = recall_at_k(required, hits, k)
        row[f"complete@{k}"] = complete_set_at_k(required, hits, k, alternatives)
        row[f"ndcg@{k}"] = ndcg_at_k(required, hits, k)
    row["precision@5"] = precision_at_k(required, hits, 5)
    row["mrr@10"] = mrr_at_k(required, hits, 10)
    row["superseded_first@5"] = superseded_rate_at_k(item.get("superseded_evidence", []), required, hits, 5)
    return row


def summarise(rows):
    """Mean of every numeric column, overall and per category, skipping None."""
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["category"], []).append(row)
    out = {}
    for name, members in groups.items():
        columns = sorted({c for r in members for c in r if c not in ("id", "category")})
        out[name] = {"n": len(members)}
        for column in columns:
            values = [r[column] for r in members if r.get(column) is not None]
            if values:
                out[name][column] = round(sum(values) / len(values), 4)
    return out
