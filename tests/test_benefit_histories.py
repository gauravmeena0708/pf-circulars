import hashlib
import json
from pathlib import Path

import pytest

from epfo.policy_history import PolicyHistory
from epfo.policy_registry import select_policy
from epfo.policy_router import route_retrieval

ROOT = Path(__file__).parents[1]
CASES = json.loads((ROOT / "eval/benefit_histories/cases.json").read_bytes())


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
def test_evidence_page_retrieval(case):
    result = route_retrieval(case["question"], case["as_of"], lambda: [])
    assert select_policy(case["question"]).id == case["policy"]
    assert any(
        c.get("document_id") == case["document"] and c["metadata"]["page_number"] == case["page"]
        for c in result["chunks"][:5]
    )
    assert "2026" in " ".join(result["policy_context"]["limitations"])


def test_histories_record_commencement_only_with_source_evidence():
    for name in ("edli_benefits", "eps_withdrawal", "nomination_death_claims"):
        h = PolicyHistory(ROOT / "policy_data" / name / "policy.json")
        assert h.snapshot("2010-01-01")["documents"] == []
        for d in h.documents.values():
            if d["effective_from"]:
                h._check_evidence(d["effective_date_evidence"], d["id"])
        assert all(r["type"] != "supersedes" for r in h.relationships)
        for d in h.documents.values():
            source = json.loads((ROOT / "policy_data" / name / d["source_file"]).read_bytes())
            assert len(source["pdf_sha256"]) == 64
            assert source["source_url"] == d["source_url"]
            local = ROOT / "policy_data" / name / d["local_pdf"]
            if local.is_file():
                assert hashlib.sha256(local.read_bytes()).hexdigest() == source["pdf_sha256"]
    h = PolicyHistory(ROOT / "policy_data/edli_benefits/policy.json")
    assert "edli-2025-12-17" not in {d["id"] for d in h.snapshot("2025-12-16")["documents"]}


def test_register_has_no_private_locations_and_preserves_unknowns():
    path = ROOT / "policy_data/benefit_source_register.json"
    text = path.read_text("utf8")
    assert "C:\\" not in text and "private/" not in text
    register = json.loads(text)
    ids = [d["id"] for d in register["documents"]]
    assert len(ids) == len(set(ids))
    assert all(d.get("inventory_digest_matches", True) for d in register["documents"])
    assert any(d["issued_on"] is None for d in register["documents"])


def test_retrospective_amendments_stay_hidden_before_issue():
    h = PolicyHistory(ROOT / "policy_data/eps_withdrawal/policy.json")
    ids = lambda cutoff: {d["id"] for d in h.snapshot(cutoff)["documents"]}
    assert "eps-amend-2026-09-25" not in ids("2026-09-17")
    assert "eps-amend-2026-09-25" in ids("2026-09-25")
    assert "eps-amend-2026-10-15" not in ids("2026-10-14")
    assert "eps-amend-2026-10-15" in ids("2026-10-15")
    for r in h.relationships:
        assert r["scope"] and r["verification"] == "source_checked"


def test_scheme_lineage_keeps_the_savings():
    x = json.loads((ROOT / "policy_data/benefit_transitions.json").read_bytes())
    assert {t for r in x["transitions"] for t in r["target_instruments"]} == {"edli_1976", "eps_1995", "fps_1971"}
    for r in x["transitions"]:
        assert "savings" in r["scope"] and "omitted" in r["evidence"]["quote"]


def test_table_d_has_bilingual_physical_pages():
    from scripts.verify_eps_table_d import read_rows

    source = json.loads((ROOT / "policy_data/eps_withdrawal/sources/eps-wb-2024-06-24.json").read_bytes())
    rows = read_rows(source, range(7, 10))
    actual = json.loads((ROOT / "policy_data/eps_withdrawal/table_d_2024.json").read_bytes())
    assert actual["pdf_sha256"] == source["pdf_sha256"]
    assert len(actual["rows"]) == 113
    assert [(r["months"], r["factor"]) for r in rows] == [(r["months"], r["factor"]) for r in actual["rows"]]
    assert actual["rows"][0]["factor"] == "0.08" and actual["rows"][-1]["factor"] == "9.33"
    import pytest

    from scripts.verify_eps_table_d import verify

    path = ROOT / "policy_data/eps_withdrawal/pdfs/eps-wb-2024-06-24.pdf"
    if path.exists():
        assert verify(source, path) == actual
        with pytest.raises(ValueError, match="disagree"):
            broken = json.loads(json.dumps(source))
            page = next(p for p in broken["pages"] if p["page_number"] == 7)
            page["text"] = page["text"].replace("0.08", "0.09")
            verify(broken, path)


def test_2026_table_iv_is_separate_and_matches_its_original():
    from scripts.verify_eps_table_d import verify_2026

    actual = json.loads((ROOT / "policy_data/eps_withdrawal/table_iv_2026.json").read_bytes())
    assert actual["document_id"] == "eps-scheme-2026-06-29"
    assert actual["table"] == "2026 Table-IV"
    assert len(actual["rows"]) == 113
    assert actual["comparison_2024"]["factors_identical"]
    assert {r["english_page"] for r in actual["rows"]} == {75, 76, 77, 78, 79}
    assert {r["hindi_page"] for r in actual["rows"]} == {33, 34, 35, 36, 37, 38}
    path = ROOT / "policy_data/eps_withdrawal/pdfs/eps-scheme-2026-06-29.pdf"
    if path.exists():
        assert verify_2026(path) == actual


def test_edli_2024_dates_and_mirror_provenance():
    h = PolicyHistory(ROOT / "policy_data/edli_benefits/policy.json")
    doc = h.documents["edli-gsr-2024-11-18"]
    assert (doc["issued_on"], doc["publication_date"], doc["effective_from"]) == (
        "2024-11-18",
        "2024-11-19",
        "2024-04-28",
    )
    assert doc["id"] not in {d["id"] for d in h.snapshot("2024-11-17")["documents"]}
    source = json.loads((ROOT / "policy_data/edli_benefits" / doc["source_file"]).read_bytes())
    assert source["official_pdf_bytes_verified"] is False
    assert source["retrieved_from"].startswith("https://www.datocms-assets.com/")
    assert source["source_url"].startswith("https://egazette.gov.in/")
