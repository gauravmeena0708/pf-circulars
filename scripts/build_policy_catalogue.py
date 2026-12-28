"""Export lightweight policy metadata and separate, on-demand text copies for GitHub Pages."""

import json
from pathlib import Path

from epfo.policy_history import PolicyHistory
from epfo.policy_registry import registered_policies

DOCUMENT_FIELDS = (
    "id",
    "title",
    "circular_no",
    "issued_on",
    "publication_date",
    "authority",
    "version_label",
    "effective_from",
    "verification",
    "source_host_kind",
    "original_source_url",
    "source_url",
    "document_role",
    "compiled_copy",
    "notes",
    "subject_evidence",
    "effective_date_evidence",
    "topics",
    "sop_family",
    "sop_role",
    "stated_version",
)
RELATION_FIELDS = (
    "id",
    "source",
    "target",
    "type",
    "scope",
    "verification",
    "evidence",
    "effective_from",
    "effective_date_evidence",
)


def reading_pages(history, doc_id):
    return [
        {"page_number": page["page_number"], "text": page["text"]}
        for page in sorted(history.pages.get(doc_id, []), key=lambda p: p["page_number"])
        if page["text"].strip()
    ]


def extend_partial_readings(texts, policies):
    """Replace a partial archive reading in the build only, using one unambiguous physical PDF."""
    candidates = {}
    for policy in policies:
        history = PolicyHistory(policy.path)
        for doc in history.documents.values():
            url = doc.get("source_url")
            if (
                not url
                or url not in texts
                or doc.get("compiled_copy")
                or doc.get("source_host_kind") == "compiled_copy"
            ):
                continue
            record = texts[url]
            total = int(record.get("total_pages") or 0)
            if not 0 < int(record.get("pages_indexed") or 0) < total:
                continue
            pages = reading_pages(history, doc["id"])
            if len(pages) != total or any(p["page_number"] != n for n, p in enumerate(pages, 1)):
                continue
            body = [page["text"] for page in pages]
            if candidates.setdefault(url, body) != body:
                candidates[url] = None
    for url, body in candidates.items():
        if body:
            texts[url] = dict(
                pages=body,
                ocr_content="\n\n".join(body),
                pages_indexed=len(body),
                total_pages=len(body),
                method="policy_pages",
            )


def export_policy(policy, output=None, archive_links=None):
    history = PolicyHistory(policy.path)
    documents = []
    for document in history.documents.values():
        exported = {k: document[k] for k in DOCUMENT_FIELDS if k in document}
        exported["compiled_copy"] = bool(
            document.get("compiled_copy") or document.get("source_host_kind") == "compiled_copy"
        )
        exported["has_page_text"] = document["id"] in history.pages
        exported["evidence_pages"] = sorted(p["page_number"] for p in history.pages.get(document["id"], []))
        if output is not None:
            pages = reading_pages(history, document["id"])
            if pages:
                # Keep text separate from the lightweight catalogue. Fetch one document only on request.
                key = f"policy/{policy.id}/{document['id']}"
                path = output / f"{key}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(dict(exported, pages=pages), ensure_ascii=False), encoding="utf8")
                exported["reading_key"] = key
            elif not exported["compiled_copy"] and archive_links:
                exported["reading_key"] = archive_links.get(document.get("source_url"))
        documents.append(exported)
    documents.sort(key=lambda d: (d["issued_on"], d["id"]), reverse=True)
    return dict(
        id=policy.id,
        label=policy.label,
        scope=policy.scope,
        reviewed_on=history.policy.get("reviewed_on"),
        documents=documents,
        relationships=[{k: r[k] for k in RELATION_FIELDS if k in r} for r in history.relationships],
        limitations=history.policy.get("limitations", []),
        topics=history.policy.get("topics", []),
    )


def build(output, archive_links=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    index = dict(schema_version=1, policies=[])
    for policy in registered_policies():
        payload = export_policy(policy, output, archive_links)
        (output / f"{policy.id}.json").write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8"
        )
        documents = [
            {
                k: d.get(k)
                for k in ("id", "title", "circular_no", "issued_on", "has_page_text", "sop_family", "sop_role")
            }
            for d in payload["documents"]
        ]
        index["policies"].append(
            dict(
                id=policy.id,
                label=policy.label,
                scope=policy.scope,
                reviewed_on=payload["reviewed_on"],
                documents=documents,
            )
        )
    inventory_path = Path(__file__).resolve().parents[1] / "policy_data/sop_catalog.json"
    inventory = json.loads(inventory_path.read_bytes())
    index["sop_families"] = inventory["families"]
    index["sop_pending_sources"] = inventory["pending_sources"]
    index["policies"].sort(key=lambda p: p["label"].casefold())
    (output / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf8"
    )
    return index


if __name__ == "__main__":
    result = build(Path("_site/data/policies"))
    print(f"Exported {len(result['policies'])} policy collections")
