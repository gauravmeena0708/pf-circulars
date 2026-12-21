// What kind of evidence a numbered source is, and whether its collection records a later change to it.
import { dateText } from "./lib";

// "Partly changed by 12 Jun 2024 <title>: <what it changes>" for each checked later change, joined.
export function laterText(changes, tr) {
  return changes
    .map(
      (c) =>
        tr(
          c.type === "supersedes"
            ? "Superseded by {value0}"
            : "Partly changed by {value0}",
          { value0: `${dateText(c.by.issued_on)} ${c.by.title || c.by.id}` },
        ) + (c.scope ? ": " + c.scope : ""),
    )
    .join("; ");
}

export function sourceKind(source) {
  const status = source?.metadata?.evidence_status || "";
  if (status.startsWith("curated source page")) return "curated";
  if (status.startsWith("supplementary")) return "supplementary";
  if (
    status.startsWith("circular named") ||
    source?.metadata?.named_in_question
  )
    return "named";
  return "general";
}

export const KIND_LABELS = {
  curated: "Checked collection",
  supplementary: "Outside the collection, unverified",
  named: "Named in your question, unverified",
  general: "General search; later changes not checked",
};

// The earliest checked supersession, else the earliest partial modification, of this source's document in the
// policy history shown with the result (already limited to the question's date).
export function laterChangeFor(source, context) {
  if (!context || !source?.document_id) return null;
  const docs = new Map((context.documents || []).map((d) => [d.id, d]));
  const changes = (context.relationships || [])
    .filter(
      (r) =>
        r.target === source.document_id &&
        r.verification === "source_checked" &&
        (r.type === "supersedes" || r.type === "partially_modifies") &&
        docs.has(r.source),
    )
    .map((r) => ({
      type: r.type,
      issued_on: docs.get(r.source).issued_on,
      by: docs.get(r.source),
      scope: r.scope || "",
      evidence: r.evidence || null,
    }))
    .sort((a, b) => a.issued_on.localeCompare(b.issued_on));
  // A stated supersession outweighs an earlier partial change, as on the chain diagram.
  return changes.find((c) => c.type === "supersedes") || changes[0] || null;
}
