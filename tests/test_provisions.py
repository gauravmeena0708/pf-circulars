import json
import sqlite3
from datetime import date

import pytest

from epfo import provisions as p
from epfo.policy_router import route_retrieval
from eval.retrieval.score import evaluate, score

TODAY = date(2026, 12, 18)


@pytest.mark.parametrize(
    "question",
    [
        "Compare EPF Scheme 2026 para 44 and 45",
        "EPF Scheme 2026 para 44-46",
        "EPF Scheme 2026 para 44 or para 45",
        "EPF Scheme 2026 paragraph 44 latest circular",
        "EPF Scheme 2026 paragraph 44 amendment",
        "EPF Scheme 2026 section 44",
        "EPF Scheme paragraph 44",
        "EPF Act 1952 section 7A vs Code 2020",
    ],
)
def test_leave_other_intents_alone(question):
    assert p.parse(question) is None


def test_direct():
    assert p.parse("ईपीएफ योजना 2026 के पैरा 46") == ("epf", 2026, "46")
    assert p.parse("EPF Act 1952 section 7-A") == ("act", 1952, "7A")
    assert not list(p.headings("127. Interest on amount due.\n128. Damages.", True))
    assert p.find("CoSS 2020 section 127", date(2025, 10, 1)) == []
    assert route_retrieval("EPS 2026 paragraph 999", TODAY.isoformat(), lambda: pytest.fail("fallback"))["chunks"] == []


def test_lookup_and_comparison(tmp_path, monkeypatch):
    path = tmp_path / "store.db"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE passages(id INTEGER PRIMARY KEY,text TEXT,metadata TEXT)")
    for year, text in [(1952, "61. Old topic\n62. Other"), (2026, "44. New"), (2026, "44. New topic\n45. Other")]:
        meta = dict(
            serial_no="STATUTE",
            source_pdf_original_filename=p.FILES["epf", year],
            date="29/06/2026",
            sha256="hash",
            page_number=86,
            page_provenance="physical_pdf_page" if year == 2026 else "unknown",
        )
        db.execute("INSERT INTO passages(text,metadata) VALUES (?,?)", (text, json.dumps(meta)))
    db.commit()
    db.close()
    assert p.find("EPF Scheme 2026 para 44", date(2026, 6, 28), path) == []
    q = "Compare EPF Scheme 1952 para 61 with its counterpart"
    monkeypatch.delenv("EPFO_CROSSWALK_FILE", raising=False)
    assert p.find(q, TODAY, path) is None
    file = tmp_path / "links.json"
    monkeypatch.setenv("EPFO_CROSSWALK_FILE", str(file))
    old, new = "epf_scheme_1952__para_61", "epf_scheme_2026__para_44"
    link = {"from": [old], "to": [new], "notes": "private"}
    review = {"status": "topic"}
    data = dict(
        schema=1,
        nodes={k: {"drafts": ["d"]} for k in (old, new)},
        drafts={"d": link},
        review={"drafts": {"d": review}},
        instruments={k.split("__")[0]: {"sha256": "hash"} for k in (old, new)},
    )
    file.write_text(json.dumps(data))
    result = p.find(q, TODAY, path)
    assert [c["text"] for c in result] == ["61. Old topic", "44. New topic"]
    assert [c["metadata"]["page_number"] for c in result] == [None, 86]
    assert "private" not in json.dumps(result)
    assert p.find(q, date(2025, 12, 1), path) == []
    for status in ["open", "scope", "correct"]:
        review["status"] = status
        file.write_text(json.dumps(data))
        assert p.find(q, TODAY, path) == []
    review["status"] = "topic"
    data["instruments"]["epf_scheme_2026"]["sha256"] = "wrong"
    file.write_text(json.dumps(data))
    assert p.find(q, TODAY, path) == []


def test_ranked_metrics():
    case = {"expected": [{"doc": "a", "page": 3, "alternative_pages": [8]}, {"doc": "b", "page": 4}]}
    hits = [{"doc": "other", "page": 3}, {"doc": "a", "page": 8}] + [{}] * 3 + [{"doc": "b", "page": 4}]
    assert score(case, {"hits": hits}) == dict(doc1=False, doc5=True, rr=0.5, page1=False, page5=True, all_pages5=False)
    assert score({"expected": []}, {"hits": []}) == {"abstained": True}
    with pytest.raises(ValueError):
        evaluate([{"id": "a"}], [])
    with pytest.raises(ValueError):
        evaluate([{"id": "a"}], [{"id": "a"}] * 2)


@pytest.mark.needs_index
def test_eps_1995_html_entries_match_local_text():
    for n in range(1, 44):
        chunks = p.find(f"EPS 1995 para {n}", TODAY)
        assert chunks
        for chunk in chunks:
            assert chunk["metadata"]["page_number"] is None
            assert chunk["metadata"]["source_url"].startswith("https://www.epfo.gov.in/eps-scheme/#")
    assert "pensionable salary" in p.find("EPS 1995 para 11", TODAY)[0]["text"]
    assert "Deleted" in p.find("EPS 1995 para 13", TODAY)[0]["text"]
    assert "Pension to the family" in p.find("EPS 1995 para 16", TODAY)[0]["text"]


def test_html_anchors_are_unique_and_stop_at_next_paragraph():
    meta = {"title": "EPS 1995", "page_number": 123}
    text = "Determination of Pensionable - (1) The pensionable salary shall be the average monthly pay."
    following = "Monthly Member's - (1) A member shall be entitled to"
    rows = [(text + "\n" + following, meta)]
    result = p._eps_excerpts(rows, "11")
    assert result[0]["text"] == text
    assert result[0]["metadata"]["page_number"] is None
    assert p._eps_excerpts(rows * 2, "11") is None
    assert p._eps_excerpts(rows, "16") is None
