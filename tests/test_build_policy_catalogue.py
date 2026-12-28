import json
from types import SimpleNamespace

from epfo.policy_registry import registered_policies
from scripts.build_policy_catalogue import build, export_policy, extend_partial_readings


def test_extend_only_unambiguous_complete_readings(monkeypatch):
    docs = {}
    pages = {}
    partial = {"pages_indexed": "1", "total_pages": "2", "ocr_content": "partial"}
    texts = {}
    for name in ("ok", "gap", "compiled", "conflict", "other"):
        url = f"https://example.org/{'conflict' if name == 'other' else name}/161.pdf"
        texts[url] = partial
        docs[name] = {"id": name, "source_url": url, "compiled_copy": name == "compiled"}
        pages[name] = [
            {"page_number": 1, "text": "Do not deduct"},
            {"page_number": 3 if name == "gap" else 2, "text": name},
        ]
    history = SimpleNamespace(documents=docs, pages=pages)
    monkeypatch.setattr("scripts.build_policy_catalogue.PolicyHistory", lambda path: history)
    extend_partial_readings(texts, [SimpleNamespace(path="example")])
    assert texts.pop(docs["ok"]["source_url"])["pages"] == ["Do not deduct", "ok"]
    assert all(value == partial for value in texts.values())


def test_static_export_uses_the_registry_and_omits_source_bodies(tmp_path):
    index = build(tmp_path)
    assert {p["id"] for p in index["policies"]} == {p.id for p in registered_policies()}
    for policy in index["policies"]:
        detail = json.loads((tmp_path / (policy["id"] + ".json")).read_bytes())
        assert len(detail["documents"]) == len(policy["documents"])
        assert all("source_file" not in d and "local_pdf" not in d for d in detail["documents"])
        assert all("pages" not in d and "text" not in d for d in detail["documents"])
        assert all(d["has_page_text"] == bool(d["evidence_pages"]) for d in detail["documents"])
    jd = json.loads((tmp_path / "jd.json").read_bytes())
    doc = next(d for d in jd["documents"] if d["id"] == "jd-2025-01-16")
    copy = json.loads((tmp_path / (doc["reading_key"] + ".json")).read_bytes())
    assert [page["page_number"] for page in copy["pages"]] == doc["evidence_pages"]
    assert all(set(page) == {"page_number", "text"} for page in copy["pages"])
    assert not any(d.get("reading_key") for d in jd["documents"] if not d["has_page_text"])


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
