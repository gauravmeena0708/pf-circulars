import { useState } from "react";
import { Check, Link2 } from "lucide-react";
import { useI18n } from "./UiLanguage.jsx";

// Copies a link that asks the same question. Where copying is blocked, the link is shown instead.
export default function ShareQuestion({ link }) {
  const { t: tr } = useI18n();
  const [copied, setCopied] = useState("");
  const [shown, setShown] = useState("");
  async function share() {
    try {
      await navigator.clipboard.writeText(link);
      setShown("");
      setCopied(link);
      setTimeout(() => setCopied(""), 2000);
    } catch {
      setShown(link);
    }
  }
  const done = copied === link;
  return (
    <div className="share-question">
      <button type="button" className="secondary" onClick={share}>
        {done ? <Check size={16} /> : <Link2 size={16} />}
        <span aria-live="polite">
          {done ? tr("Link copied") : tr("Share question")}
        </span>
      </button>
      {shown === link && (
        <input
          readOnly
          autoFocus
          aria-label={tr("Link to this question")}
          value={link}
          onFocus={(e) => e.target.select()}
        />
      )}
    </div>
  );
}
