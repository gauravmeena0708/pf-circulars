"""Run explicitly: python -m pytest -q research/recursive_retrieval/benchmark/test_benchmark.py"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

import make_candidates  # noqa: E402
import metrics  # noqa: E402


def test_ranks_count_each_page_once_and_match_by_url():
    expected = [{"doc": "a", "page": 2}, {"doc": "jd-2024", "url": "https://x/b.pdf", "page": 1}]
    hits = [
        {"doc": "a", "page": 1},
        {"doc": "a", "page": 1},
        {"doc": "other.pdf", "url": "https://x/b.pdf", "page": 1},
        {"doc": "a", "page": 2},
    ]
    assert metrics.first_rank(expected, hits) == 2
    assert metrics.recall_at_k(expected, hits, 2) == 0.5
    assert metrics.recall_at_k(expected, hits, 3) == 1.0
    assert metrics.complete_set_at_k(expected, hits, 2) == 0
    assert metrics.complete_set_at_k(expected, hits, 3) == 1
    assert metrics.recall_at_k(expected, hits, 1, use_page=False) == 0.5


def test_ndcg_is_one_for_a_perfect_ranking():
    expected = [{"doc": "a"}, {"doc": "b"}]
    assert metrics.ndcg_at_k(expected, [{"doc": "a"}, {"doc": "b"}], 5) == 1.0
    assert 0 < metrics.ndcg_at_k(expected, [{"doc": "x"}, {"doc": "a"}, {"doc": "b"}], 5) < 1


def test_superseded_document_ranked_before_the_current_one_is_counted():
    old, new = [{"doc": "old"}], [{"doc": "new"}]
    assert metrics.superseded_rate_at_k(old, new, [{"doc": "old"}, {"doc": "new"}], 5) == 1
    assert metrics.superseded_rate_at_k(old, new, [{"doc": "new"}, {"doc": "old"}], 5) == 0
    assert metrics.superseded_rate_at_k([], new, [{"doc": "old"}], 5) is None


def test_unanswerable_items_score_abstention():
    item = {"id": "u/1", "category": "unanswerable", "required_evidence": []}
    assert metrics.score_item(item, [])["empty"] == 1
    assert metrics.score_item(item, [{"doc": "a"}])["empty"] == 0


def test_candidates_come_only_from_checked_relationships_and_match_the_schema():
    items = list(make_candidates.candidates())
    assert items, "the curated histories should yield candidates"
    schema = json.loads((HERE / "schema.json").read_text(encoding="utf8"))
    allowed = set(schema["properties"])
    for item in items:
        assert set(item) <= allowed
        assert item["verification"] == "candidate" and item["expected_answer"] is None
        assert item["required_evidence"] and all(e["issued_on"] <= item["as_of"] for e in item["required_evidence"])
        if item["category"] == "supersession":
            assert item["superseded_evidence"]
