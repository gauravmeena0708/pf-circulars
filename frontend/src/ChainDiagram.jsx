import { useEffect, useRef, useState } from "react";
import { buildChains, visible } from "./chains.js";
import { useI18n } from "./UiLanguage.jsx";
import { laterText } from "./evidence.js";
import { dateText } from "./lib";

// Chains of linked circulars in one policy history. Stops are evenly spaced in issue order (not a time
// scale); arcs run from a later circular back to the one it acts on. Nothing here says an instruction is
// in force: "no later change recorded" only reports what this collection records.
const STOP = 150;
const LIMIT = 8;
const TYPES = {
  supersedes: ["✕", "supersedes"],
  partially_modifies: ["△", "partly modifies"],
  clarifies: ["?", "clarifies"],
  references: ["↗", "refers to"],
};
const STATES = {
  superseded: "Later circular states supersession",
  modified: "Later circular states a partial change",
  none: "No later change recorded",
};
const lift = (span) => Math.min(96, 24 + 16 * (span - 1));

function Rail({ arcs, count, id, tr }) {
  const height =
    Math.max(36, ...arcs.map((a) => lift(Math.abs(a.from - a.to)))) + 26;
  const y = height - 10;
  const x = (i) => STOP / 2 + i * STOP;
  return (
    <svg
      width={count * STOP}
      height={height}
      className="rail-svg"
      aria-hidden="true"
      focusable="false"
    >
      <defs>
        {Object.keys(TYPES).map((t) => (
          <marker
            key={t}
            id={`ah-${id}-${t}`}
            viewBox="0 0 8 8"
            refX="4"
            refY="4"
            markerWidth="7"
            markerHeight="7"
            orient="auto-start-reverse"
          >
            <path d="M0,0 L8,4 L0,8 z" className={"arrow " + t} />
          </marker>
        ))}
      </defs>
      <line x1={x(0)} x2={x(count - 1)} y1={y} y2={y} className="rail-line" />
      {arcs.map((a) => {
        const h = lift(Math.abs(a.from - a.to));
        const x1 = x(a.from);
        const x2 = x(a.to);
        const unresolved = a.verification !== "source_checked";
        const [glyph, word] = TYPES[a.type];
        const label =
          glyph + " " + tr(word) + (unresolved ? " " + tr("(unresolved)") : "");
        const width = label.length * 6.2 + 12;
        return (
          <g
            key={a.id || `${a.source}-${a.target}-${a.type}`}
            className={"arc " + a.type + (unresolved ? " unresolved" : "")}
          >
            <title>
              {tr(word) +
                (unresolved ? " " + tr("(unresolved)") : "") +
                (a.scope ? ": " + a.scope : "")}
            </title>
            <path
              d={`M${x1},${y - 6} C${x1},${y - h * 1.33} ${x2},${y - h * 1.33} ${x2},${y - 6}`}
              markerEnd={`url(#ah-${id}-${a.type})`}
            />
            <rect
              x={(x1 + x2) / 2 - width / 2}
              y={y - h - 9}
              width={width}
              height="17"
              rx="8"
            />
            <text x={(x1 + x2) / 2} y={y - h + 3} textAnchor="middle">
              {label}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function Lane({ lane, n, id, open, toggle, onStop, tr }) {
  const scroller = useRef(null);
  const shown = visible(lane, open ? Infinity : LIMIT);
  useEffect(() => {
    if (scroller.current)
      scroller.current.scrollLeft = scroller.current.scrollWidth;
  }, [open]);
  const move = (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const li = event.currentTarget.parentElement;
    const next =
      event.key === "ArrowLeft"
        ? li.previousElementSibling
        : li.nextElementSibling;
    if (next) {
      event.preventDefault();
      next.querySelector("button").focus();
    }
  };
  return (
    <div className="lane">
      <div className="lane-head">
        <strong>{tr("Chain {value0}", { value0: n })}</strong>
        <span>
          {tr("{value0} circulars, {value1} recorded links", {
            value0: lane.nodes.length,
            value1: lane.arcs.length,
          })}
        </span>
        {lane.nodes.length > LIMIT && (
          <button type="button" className="lane-more" onClick={toggle}>
            {shown.hidden
              ? tr("Show all {value0} ({value1} earlier hidden)", {
                  value0: lane.nodes.length,
                  value1: shown.hidden,
                })
              : tr("Show the newest {value0}", { value0: LIMIT })}
          </button>
        )}
      </div>
      <div className="lane-scroll" ref={scroller}>
        <div
          className="lane-track"
          style={{ width: shown.nodes.length * STOP }}
        >
          <Rail arcs={shown.arcs} count={shown.nodes.length} id={id} tr={tr} />
          <ol
            className="lane-stops"
            style={{
              gridTemplateColumns: `repeat(${shown.nodes.length}, ${STOP}px)`,
            }}
          >
            {shown.nodes.map(({ doc, change, changes }) => (
              <li key={doc.id}>
                <button
                  type="button"
                  className={"stop " + change}
                  onClick={() => onStop?.(doc.id)}
                  onKeyDown={move}
                  title={changes.length ? laterText(changes, tr) : undefined}
                  aria-label={`${dateText(doc.issued_on)}, ${doc.title || doc.id}. ${changes.length ? laterText(changes, tr) : tr(STATES[change])}.`}
                >
                  <span className="stop-dot" aria-hidden="true" />
                  <time dateTime={doc.issued_on}>
                    {dateText(doc.issued_on)}
                  </time>
                  <span className="stop-title">
                    {doc.title || doc.version_label || doc.id}
                  </span>
                  <span className="stop-state">{tr(STATES[change])}</span>
                  {doc.status === "source_unverified" && (
                    <span className="stop-chip">
                      {tr("Original unverified")}
                    </span>
                  )}
                  {doc.document_role === "consultation" && (
                    <span className="stop-chip">
                      {tr("Consultation draft")}
                    </span>
                  )}
                </button>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </div>
  );
}

export default function ChainDiagram({
  documents,
  relationships,
  onStop,
  idPrefix = "chain",
}) {
  const { t: tr } = useI18n();
  const [open, setOpen] = useState(() => new Set());
  // Narrow screens show the text list instead of the rail.
  const [narrow] = useState(() =>
    Boolean(window.matchMedia?.("(max-width: 640px)").matches),
  );
  const chains = buildChains(documents || [], relationships || []);
  if (!chains.lanes.length) return null;
  const byId = new Map((documents || []).map((d) => [d.id, d]));
  const verbs = {
    supersedes: "supersedes",
    partially_modifies: "partly modifies",
    clarifies: "clarifies",
    references: "refers to",
  };
  return (
    <section className="chains" aria-label={tr("How these circulars connect")}>
      <div className="chains-head">
        <h3>{tr("How these circulars connect")}</h3>
        <p>
          {tr(
            chains.lanes.length === 1
              ? "{value0} of {value1} entries are joined by recorded relationships, in one chain."
              : "{value0} of {value1} entries are joined by recorded relationships, in {value2} chains.",
            {
              value0: chains.linked,
              value1: documents.length,
              value2: chains.lanes.length,
            },
          )}{" "}
          {chains.unlinked > 0 &&
            tr(
              "{value0} with no recorded relationship appear only in the list below.",
              {
                value0: chains.unlinked,
              },
            )}{" "}
          {tr(
            "Stops are in issue order, not to scale. “No later change recorded” means none is recorded here, not that the instruction is in force.",
          )}
        </p>
      </div>
      <ul className="chain-legend">
        {Object.entries(TYPES).map(([t, [g, w]]) => (
          <li key={t} className={"arc-key " + t}>
            <i aria-hidden="true" />
            {g} {tr(w)}
          </li>
        ))}
        <li className="arc-key unresolved">
          <i aria-hidden="true" />
          {tr("faint: relationship unresolved")}
        </li>
        {Object.entries(STATES).map(([k, v]) => (
          <li key={k} className={"stop-key " + k}>
            <i aria-hidden="true" />
            {tr(v)}
          </li>
        ))}
      </ul>
      <div className="lanes">
        {chains.lanes.map((lane, i) => {
          const key = lane.nodes[lane.nodes.length - 1].doc.id;
          return (
            <Lane
              key={key}
              lane={lane}
              n={i + 1}
              id={`${idPrefix}-${i}`}
              open={open.has(key)}
              toggle={() =>
                setOpen((current) => {
                  const next = new Set(current);
                  if (!next.delete(key)) next.add(key);
                  return next;
                })
              }
              onStop={onStop}
              tr={tr}
            />
          );
        })}
      </div>
      <details className="chain-text" open={narrow || undefined}>
        <summary>{tr("Relationships as text")}</summary>
        <ol>
          {chains.lanes.map((lane, i) => (
            <li key={i}>
              <strong>{tr("Chain {value0}", { value0: i + 1 })}</strong>
              <ul>
                {[...lane.arcs]
                  .sort((a, b) => b.from - a.from)
                  .map((a) => {
                    const s = byId.get(a.source);
                    const t = byId.get(a.target);
                    return (
                      <li key={a.id || `${a.source}-${a.target}-${a.type}`}>
                        {dateText(s.issued_on)} {s.title} — {tr(verbs[a.type])}{" "}
                        (
                        {a.verification === "source_checked"
                          ? tr("quote checked")
                          : tr("unresolved")}
                        ) — {dateText(t.issued_on)} {t.title}
                        {a.scope ? `. ${a.scope}` : ""}
                      </li>
                    );
                  })}
              </ul>
            </li>
          ))}
        </ol>
      </details>
    </section>
  );
}
