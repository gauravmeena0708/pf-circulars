import json

from epfo.policy_registry import registered_policies
from scripts.build_policy_catalogue import build, export_policy


def test_static_export_uses_the_registry_and_omits_source_bodies(tmp_path):
    index = build(tmp_path)
    assert {p["id"] for p in index["policies"]} == {p.id for p in registered_policies()}
    for policy in index["policies"]:
        detail = json.loads((tmp_path / (policy["id"] + ".json")).read_bytes())
        assert len(detail["documents"]) == len(policy["documents"])
        assert all("source_file" not in d and "local_pdf" not in d for d in detail["documents"])
        assert all("pages" not in d and "text" not in d for d in detail["documents"])
        assert all(d["has_page_text"] == bool(d["evidence_pages"]) for d in detail["documents"])


def test_export_preserves_dates_and_unverified_evidence():
    registry = {p.id: p for p in registered_policies()}
    eps = export_policy(registry["eps_withdrawal"])
    doc = next(d for d in eps["documents"] if d["id"] == "eps-amend-2026-09-25")
    assert (doc["issued_on"], doc["publication_date"], doc["effective_from"]) == (
        "2026-09-25",
        "2026-09-29",
        "2026-09-17",
    )
    benefits = export_policy(registry["employee_benefits"])
    assert any(not d["has_page_text"] for d in benefits["documents"])
    jd = export_policy(registry["jd"])
    assert any(r["verification"] != "source_checked" for r in jd["relationships"])
    assert jd["limitations"]


def test_legacy_compilation_is_not_presented_as_an_original():
    policy = next(p for p in registered_policies() if p.id == "foreign_visit")
    exported = export_policy(policy)
    doc = next(d for d in exported["documents"] if d["id"] == "delegation-foreign-2016-05-02")
    assert doc["source_host_kind"] == "compiled_copy"
    assert doc["compiled_copy"] is True
