"""Registered policy histories with explicit, conservative hybrid fallback."""

import json
import logging
import re
from datetime import datetime
from functools import lru_cache

from epfo import named_circulars, provisions
from epfo.policy_history import PolicyHistory, UnknownPolicyMatter, _date
from epfo.policy_registry import registered_policies, select_policy

LOG = logging.getLogger(__name__)


def is_jd_question(query):
    """Compatibility helper; the registry owns all routing expressions."""
    return next(p for p in registered_policies() if p.id == "jd").matches(query)


def _issued_on(metadata):
    value = metadata.get("date")
    if not value:
        return None
    for pattern in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y"):
        try:
            return datetime.strptime(str(value).strip(), pattern).date()
        except ValueError:
            pass
    return None


def _named_index_chunks(named_search, cutoff):
    """Indexed excerpts of a circular the question names. Extra evidence, so a failure is not fatal."""
    if named_search is None:
        return []
    try:
        return named_search(cutoff)
    except Exception:
        LOG.warning("Named circular lookup failed", exc_info=True)
        return []


def _mark_named_pages(query, history, report, chunks):
    """Mark the best pages of curated circulars the question names, adding pages not yet included."""
    dates = {d.isoformat() for d in named_circulars.named_dates(query)}
    named = []
    for doc in report["documents"]:
        if doc["issued_on"] not in dates and not named_circulars.names_number(query, doc["circular_no"]):
            continue
        if doc["status"] == "not_yet_effective" or doc.get("document_role") == "consultation":
            continue
        for _, page in named_circulars.rank(query, history.pages.get(doc["id"], []))[: named_circulars.MAX_SOURCES]:
            chunk = next(
                (
                    c
                    for c in chunks
                    if c.get("document_id") == doc["id"] and c["metadata"]["page_number"] == page["page_number"]
                ),
                None,
            )
            if chunk is None:
                chunk = _page_chunk(doc, page, "curated source page; applicability not certified")
            chunk["metadata"]["named_in_question"] = True
            named.append(chunk)
    return named + [c for c in chunks if not any(c is n for n in named)]


def _page_chunk(doc, page, evidence_status):
    return {
        "document_id": doc["id"],
        "text": page["text"],
        "metadata": {
            "title": doc["title"],
            "circular_no": doc["circular_no"],
            "date": doc["issued_on"],
            "english_pdf_link": doc["source_url"],
            "source_host_kind": doc.get("source_host_kind", "issuer_hosted"),
            "authority": doc.get("authority"),
            "page_number": page["page_number"],
            "page_provenance": "physical_pdf_page",
            "evidence_status": evidence_status,
            "policy_document_status": doc["status"],
        },
    }


@lru_cache(maxsize=128)
def _catalogue(path):
    return tuple((d["title"].casefold(), d["id"], d["issued_on"]) for d in json.loads(path.read_bytes())["documents"])


def _policy_leads(query, as_of, policies):
    """Additional search results only. An ambiguous question cannot establish policy scope."""
    prefix = " ".join(query.casefold().split())
    for policy in policies:
        try:
            titles = set()
            if len(prefix) >= 60 and not prefix.endswith("?"):
                titles = {
                    key
                    for title, key, issued in _catalogue(policy.path)
                    if title.startswith(prefix) and issued <= as_of
                }
            if not titles and not (
                policy.suggest
                and re.search(policy.suggest, query, re.I)
                and not (policy.exclude and re.search(policy.exclude, query, re.I))
            ):
                continue
            history = PolicyHistory(policy.path)
            report = history.search(query, as_of)
            docs = {
                d["id"]: d
                for d in report["documents"]
                if d["status"] != "not_yet_effective" and d.get("document_role") != "consultation"
            }
            leads = []
            for e in report["evidence"]:
                key = e["document_id"]
                if key not in docs or (titles and key not in titles):
                    continue
                page = history.page(key, e["metadata"]["page_number"])
                leads.append(
                    _page_chunk(
                        docs[key],
                        page,
                        "Possible topic match only. Confirm the subject with the user before applying this source.",
                    )
                )
                if len(leads) == 3:
                    break
            if leads:
                return leads
        except (OSError, KeyError, ValueError):
            LOG.warning("Could not load supplementary policy pages for %s", policy.id)
    return []


def route_retrieval(query, as_of, hybrid_search, mode="auto", history_factory=None, topic=None, named_search=None):
    """Return answer chunks plus a separate policy review report.

    ``hybrid_search`` is lazy so curated evidence works without embedding services.
    Fallback is supplementary evidence, never a legal-currentness determination.
    ``named_search(cutoff)`` returns excerpts of circulars the question names by date or number.
    """
    cutoff = _date(as_of)
    policies = registered_policies()
    if mode not in {"auto", "hybrid", *(p.id for p in policies)}:
        raise ValueError("Unknown retrieval mode")
    # A numbered provision in a specific edition takes priority over a topical
    # keyword. Explicit policy/matter choices still belong to the curated route.
    if mode in {"auto", "hybrid"} and not topic:
        exact = provisions.find(query, cutoff)
        if exact is not None:
            return {"route": "hybrid", "chunks": exact, "policy_context": None, "report": None}
    policy = select_policy(query, mode, policies)
    if policy is None:
        if topic:
            raise ValueError('Choose a policy collection before selecting a matter')
        chunks = hybrid_search()
        if mode == "auto":
            leads = _policy_leads(query, as_of, policies)
            if leads:
                # Keep a general search result first for questions without an explicit topic.
                chunks = [chunk for chunk in chunks if (_issued_on(chunk.get("metadata", {})) or cutoff) <= cutoff]
                chunks = chunks[:1] + leads + chunks[1:]
        chunks = named_circulars.add_named(chunks, _named_index_chunks(named_search, cutoff))
        return {"route": "hybrid", "chunks": chunks, "policy_context": None, "report": None}

    warning = None
    try:
        history = history_factory() if history_factory else PolicyHistory(policy.path)
        if topic and topic not in {t['id'] for t in history.policy.get('topics', [])}:
            raise UnknownPolicyMatter('Unknown matter in this policy collection')
        report = history.search(query, as_of, topics=[topic] if topic else None)
    except UnknownPolicyMatter:
        raise
    except (OSError, ValueError, KeyError):
        # Do not present a failed policy load as a successful verification pass.
        warning = f"Curated {policy.label} evidence could not be loaded; policy verification is unavailable."
        report = {
            "as_of": as_of,
            "documents": [],
            "relationships": [],
            "evidence": [],
            "coverage": {},
            "limitations": [warning],
        }

    documents = {d["id"]: d for d in report["documents"]}
    chunks = []
    included_pages = set()
    for evidence in report["evidence"]:
        doc = documents[evidence["document_id"]]
        if doc["status"] == "not_yet_effective":
            continue
        item = {
            **evidence,
            "text": evidence["parent_context"],
            "metadata": {
                **evidence["metadata"],
                "evidence_status": "curated source page; applicability not certified",
                "policy_document_status": doc["status"],
            },
        }
        chunks.append(item)
        included_pages.add((evidence["document_id"], evidence["metadata"]["page_number"]))
    # Relationship and commencement pages must reach generation even if the
    # small-window search did not rank them. They carry their own source numbers.
    if warning is None:
        required = [r["evidence"] for r in report["relationships"] if r["verification"] == "source_checked"]
        required += [d["effective_date_evidence"] for d in report["documents"] if d.get("effective_date_evidence")]
        for evidence in required:
            key = evidence["document_id"], evidence["page_number"]
            if key in included_pages:
                for chunk in chunks:
                    if chunk.get("document_id") == key[0] and chunk["metadata"]["page_number"] == key[1]:
                        chunk["metadata"]["policy_change_evidence"] = True
                continue
            doc = documents[key[0]]
            if doc["status"] == "not_yet_effective":
                continue
            page = history.page(*key)
            chunk = _page_chunk(doc, page, "curated relationship or commencement page")
            chunk["metadata"]["policy_change_evidence"] = True
            chunks.append(chunk)
            included_pages.add(key)

    supporting = []
    fallback_reason = ""
    if (
        warning
        or not report["evidence"]
        or report["coverage"].get("documents_without_page_text")
        or report["coverage"].get("omitted_by_budget")
    ):
        fallback_reason = (
            warning or f"Curated {policy.label} coverage is incomplete; supplementary hybrid results remain unverified."
        )
        try:
            candidates = hybrid_search()
        except Exception:
            candidates = []
            fallback_reason += " Supplementary search is unavailable."
        known = {d["circular_no"].casefold().replace(" ", ""): d for d in documents.values()}
        for candidate in candidates:
            meta = candidate.get("metadata", {})
            title = meta.get("title") or ""
            if not policy.matches(title + " " + candidate.get("text", "")):
                continue
            selected_topics = report.get('selected_topics', [])
            if selected_topics and not set(selected_topics).intersection(
                history.matching_topics(title + ' ' + candidate.get('text', ''))
            ):
                continue
            # A consultation (draft, call for comments) is never operative evidence, so its indexed
            # passages must not return through the supplementary hybrid path either.
            own = documents.get(meta.get("policy_document_id"))
            if own and own.get("document_role") == "consultation":
                continue
            issued = _issued_on(meta)
            # Unknown dates cannot safely enter a historical evidence packet.
            if issued is None or issued > cutoff:
                continue
            doc = known.get(str(meta.get("circular_no", "")).casefold().replace(" ", ""))
            if doc and doc["status"] == "not_yet_effective":
                continue
            supporting_metadata = {
                **meta,
                "evidence_status": "supplementary hybrid source; amendment and applicability unverified",
            }
            # Legacy OCR imports can contain a document-wide range masquerading
            # as a chunk page. Only explicitly mapped pages keep a page claim.
            if meta.get("page_provenance") != "physical_pdf_page":
                supporting_metadata.update(page_number=None, page_provenance="document_only")
            supporting.append({**candidate, "metadata": supporting_metadata})
        chunks.extend(supporting)

    if warning is None:
        chunks = _mark_named_pages(query, history, report, chunks)
    if not any(c["metadata"].get("named_in_question") for c in chunks):
        drafts = [d for d in documents.values() if d.get("document_role") == "consultation"]
        named = [
            c
            for c in _named_index_chunks(named_search, cutoff)
            if not any(
                c["metadata"].get("policy_document_id") == d["id"]
                or named_circulars.same_number(c["metadata"].get("circular_no"), d["circular_no"])
                for d in drafts
            )
        ]
        for chunk in named:
            chunk["metadata"]["evidence_status"] = (
                "circular named in the question; amendment and applicability unverified"
            )
        chunks = named_circulars.add_named(chunks, named)

    context = {
        "as_of": as_of,
        "scope": policy.scope,
        "policy_id": policy.id,
        "policy_label": policy.label,
        "date_semantics": "Instructions issued by this date; not a complete retrospective legal applicability determination.",
        "conclusion": "complete_applicability_not_established",
        "documents": [
            {
                k: d.get(k)
                for k in (
                    "id",
                    "title",
                    "version_label",
                    "authority",
                    "notes",
                    "source_host_kind",
                    "original_source_url",
                    "circular_no",
                    "issued_on",
                    "effective_from",
                    "status",
                )
            }
            for d in documents.values()
        ],
        "relationships": report["relationships"],
        "coverage": report["coverage"],
        "limitations": report["limitations"],
        "fallback_reason": fallback_reason,
        "topics": report.get('topics', []),
        "selected_topics": report.get('selected_topics', []),
        "supporting_source_count": len(supporting),
    }
    return {"route": policy.route, "chunks": chunks, "policy_context": context, "report": report}
