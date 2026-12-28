import {
  AlertTriangle,
  ArrowUpRight,
  Check,
  CircleHelp,
  GitBranch,
} from "lucide-react";
import { laterChanges } from "./chains.js";
import ReadingLink from "./ReadingLink.jsx";
import { useI18n } from "./UiLanguage.jsx";
import { dateText, showTimelineEntry } from "./lib";

export function Status({ children, kind = "neutral" }) {
  return (
    <span className={"status " + kind}>
      <i />
      {children}
    </span>
  );
}

export default function Timeline({
  documents,
  relationships,
  onDocument,
  available,
}) {
  const { t: tr } = useI18n();
  return (
    <div className="timeline">
      {[...documents]
        .sort((a, b) => b.issued_on.localeCompare(a.issued_on))
        .map((d, i) => {
          const checked = d.status !== "source_unverified";
          const relations = relationships.filter((r) => r.source === d.id);
          const later = laterChanges(d.id, relationships, documents);
          return (
            <article
              key={d.id}
              id={"timeline-" + d.id}
              tabIndex={-1}
              className={"timeline-item " + (!checked ? "unverified" : "")}
            >
              <div className="timeline-dot">
                {checked ? <Check size={11} /> : <CircleHelp size={11} />}
              </div>
              <div className="timeline-date">
                {dateText(d.issued_on)}
                {i === 0 && <span>{tr("Most recent in inventory")}</span>}
              </div>
              <h3>{d.title || d.version_label || d.id}</h3>
              <code>{d.circular_no}</code>
              <div className="timeline-status">
                <Status kind={checked ? "teal" : "gold"}>
                  {checked ? tr("Source checked") : tr("Original unverified")}
                </Status>
                <span>
                  {d.effective_from
                    ? tr("Commencement recorded: {value0}", {
                        value0: dateText(d.effective_from),
                      })
                    : tr("Commencement unverified")}
                </span>
              </div>
              {later.length > 0 && (
                <div
                  className={
                    "changed-later" +
                    (later.some((c) => c.type === "supersedes")
                      ? " superseded"
                      : "")
                  }
                >
                  <strong>
                    <AlertTriangle size={13} aria-hidden="true" />
                    {later.length === 1
                      ? tr("A later circular states a change to this one")
                      : tr(
                          "{value0} later circulars state changes to this one",
                          {
                            value0: later.length,
                          },
                        )}
                  </strong>
                  {later.map((c) => (
                    <div key={c.by.id + c.type} className="changed-later-item">
                      {tr(
                        c.type === "supersedes"
                          ? "Superseding circular:"
                          : "Circular making a partial change:",
                      )}{" "}
                      <button
                        type="button"
                        className="text-button"
                        onClick={() => showTimelineEntry(c.by.id)}
                      >
                        {dateText(c.by.issued_on)} {c.by.title || c.by.id}
                      </button>
                      {c.scope && <p>{c.scope}</p>}
                      {c.evidence?.quote && (
                        <details>
                          <summary>
                            {tr("Read the quote from the later circular")}
                          </summary>
                          <blockquote>{c.evidence.quote}</blockquote>
                        </details>
                      )}
                    </div>
                  ))}
                </div>
              )}
              {relations.map((r) => (
                <div className="relationship" key={r.id}>
                  <GitBranch size={14} />
                  <div>
                    <strong>{r.type.replaceAll("_", " ")}</strong> ·{" "}
                    {r.verification === "source_checked"
                      ? tr("Source passage checked")
                      : tr("Target unresolved")}
                    <p>{r.scope}</p>
                  </div>
                </div>
              ))}
              {(d.pdf_url || available?.(d)) && (
                <button className="text-button" onClick={() => onDocument(d)}>
                  {tr("Review source")}
                  <ArrowUpRight size={14} />
                </button>
              )}
              <ReadingLink readingKey={d.reading_key} sourceUrl={d.source_url} />
            </article>
          );
        })}
    </div>
  );
}
