import json
from pathlib import Path

from epfo.policy_history import PolicyHistory
from epfo.policy_registry import registered_policies, select_policy
from epfo.policy_router import route_retrieval

ROOT = Path(__file__).parents[1]
BASE = ROOT / "policy_data"


def test_inventory_references_real_histories_and_preserves_pending_dates():
    index = json.loads((BASE / "sop_catalog.json").read_bytes())
    registry = {p.id: p for p in registered_policies()}
    for family in index["families"]:
        h = PolicyHistory(registry[family["policy_id"]].path)
        assert family["documents"]
        for id in family["documents"]:
            assert h.documents[id]["sop_family"] == family["id"]
            assert h.documents[id]["sop_role"]
    assert all(p["issued_on"] is None for p in index["pending_sources"])
    assert any(p["id"] == "exemption_2026_original" for p in index["pending_sources"])
    assert any(p["kind"] == "manual" for p in index["pending_sources"])


def test_sop_release_and_software_deployment_are_distinct():
    h = PolicyHistory(BASE / "account_freezing/policy.json")
    sop = h.documents["freeze-2023-12-22"]
    deployment = h.documents["freeze-2024-07-04"]
    assert sop["effective_from"] == "2023-12-22"
    assert deployment["effective_from"] == "2024-06-30"
    assert deployment["sop_role"] == "deployment" and deployment["stated_version"] is None
    assert deployment["id"] not in {d["id"] for d in h.snapshot("2024-07-03")["documents"]}
    assert h.relationships[0]["type"] == "references"


def test_generic_supersession_target_is_unverified():
    h = PolicyHistory(BASE / "inoperative_accounts/policy.json")
    assert h.documents["inoperative-2024-08-02"]["stated_version"] == "2.0"
    assert h.documents["inoperative-2024-02-07"]["stated_version"] is None
    assert h.relationships[0]["verification"] == "target_unverified"
    assert "inoperative-2024-08-02" not in {d["id"] for d in h.snapshot("2024-08-01")["documents"]}


def test_inspection_implementation_has_its_own_commencement():
    h = PolicyHistory(BASE / "establishment_inspection/policy.json")
    d = h.documents["inspection-2023-07-31"]
    assert d["issued_on"] == "2023-07-31" and d["effective_from"] == "2023-08-01"
    assert (
        next(d for d in h.snapshot("2023-07-31")["documents"] if d["id"] == "inspection-2023-07-31")["status"]
        == "not_yet_effective"
    )


def test_sop_and_enclosing_letter_have_separate_dates_and_pages():
    h = PolicyHistory(BASE / "exemption/policy.json")
    original = h.documents["ex-surrender-sop-2023-10-30"]
    letter = h.documents["exemption-2024-08-13-22e956"]
    assert original["issued_on"] == "2023-10-30" and original["subject_evidence"]["page_number"] == 3
    assert letter["sop_role"] == "deployment"
    assert letter["id"] not in {d["id"] for d in h.snapshot("2023-10-30")["documents"]}


def test_parliament_cover_date_wins_over_catalogue_stamp():
    h = PolicyHistory(BASE / "parliament_questions/policy.json")
    assert h.documents["pq-2015-08-03"]["issued_on"] == "2015-08-03"


def test_sop_queries_use_curated_histories_without_hybrid_models():
    def no_hybrid():
        return []

    for question, expected in [
        ("transaction-less accounts SOP version 2", "inoperative_accounts"),
        ("freezing and defreezing UAN SOP", "account_freezing"),
        ("inspection of establishments SOP FAQs", "establishment_inspection"),
        ("employer DSC approval procedure", "employer_dsc"),
        ("SOP for hiring accommodation for EPFO offices", "office_accommodation"),
        ("SOP for handling Parliament Questions", "parliament_questions"),
    ]:
        assert select_policy(question).id == expected
        result = route_retrieval(question, "2026-12-19", no_hybrid)
        assert result["policy_context"]["policy_id"] == expected
        assert result["chunks"]
        assert all(c["metadata"]["page_provenance"] == "physical_pdf_page" for c in result["chunks"])


def test_source_checked_sop_links_have_exact_quotes():
    for g in ("account_freezing", "claim_forms_payments"):
        h = PolicyHistory(BASE / g / "policy.json")
        for relation in h.relationships:
            if relation["verification"] == "source_checked":
                h._check_evidence(relation["evidence"], relation["source"])


def test_first_inoperative_sop_replaces_earlier_circulars_but_not_the_gazette_amendments():
    h = PolicyHistory(BASE / "inoperative_accounts/policy.json")
    replaced = {r["target"] for r in h.relationships if r["source"] == "inoperative-2024-02-07"}
    assert {"inoperative-2011-03-11", "inoperative-2014-07-28", "inoperative-2016-12-07"} <= replaced
    assert not replaced & {"inoperative-2014-07-08", "inoperative-interest-2015-01-12"}
    corrected = next(r for r in h.relationships if r["source"] == "epf-corrigenda-2026-08-04")
    assert corrected["type"] == "partially_modifies" and "paragraph 55" in corrected["scope"]
