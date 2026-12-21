import {
  AlertTriangle,
  CircleDashed,
  CircleHelp,
  ShieldCheck,
} from "lucide-react";
import {
  KIND_LABELS,
  laterChangeFor,
  laterText,
  sourceKind,
} from "./evidence.js";
import { useI18n } from "./UiLanguage.jsx";
import { dateText } from "./lib";

const ICONS = {
  curated: ShieldCheck,
  supplementary: CircleDashed,
  named: CircleHelp,
  general: CircleDashed,
};

// One chip per numbered source, in citation order: its date, what kind of evidence it is, and whether
// the policy history records a later change to it. Order is by citation number, never by date, so the
// newest source does not read as the operative one.
export default function EvidenceStrip({
  sources,
  context,
  currency,
  onSource,
}) {
  const { t: tr } = useI18n();
  if (!sources?.length) return null;
  const newer = currency?.newer_related?.length || 0;
  return (
    <div
      className="evidence-strip"
      role="group"
      aria-label={tr("Sources at a glance")}
    >
      {sources.map((s) => {
        const kind = sourceKind(s);
        const Icon = ICONS[kind];
        const later = laterChangeFor(s, context);
        return (
          <button
            type="button"
            key={s.id}
            className={"evidence-chip " + kind}
            onClick={() => onSource(s.id)}
            title={
              (s.metadata?.title || "") +
              (later ? "\n" + laterText([later], tr) : "")
            }
          >
            <span className="chip-num">[{s.id}]</span>
            <span className="chip-date">
              {s.metadata?.date
                ? dateText(s.metadata.date)
                : tr("Date unavailable")}
            </span>
            <span className="chip-kind">
              <Icon size={13} aria-hidden="true" />
              {tr(KIND_LABELS[kind])}
            </span>
            {later && (
              <span className="chip-later">
                <AlertTriangle size={12} aria-hidden="true" />
                {later.type === "supersedes"
                  ? tr("Later circular states supersession: {value0}", {
                      value0: dateText(later.issued_on),
                    })
                  : tr("Later circular states a partial change: {value0}", {
                      value0: dateText(later.issued_on),
                    })}
              </span>
            )}
          </button>
        );
      })}
      {newer > 0 && (
        <a className="evidence-newer" href="#currency-notice">
          {tr(
            "{value0} newer related circulars found; not checked for supersession",
            {
              value0: newer,
            },
          )}
        </a>
      )}
    </div>
  );
}
