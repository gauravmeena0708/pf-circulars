import { useEffect, useState } from "react";
import { ArrowUpRight } from "lucide-react";
import { useI18n } from "./UiLanguage.jsx";

const archive = "https://gauravmeena0708.github.io/pf-circulars/";
let lookup;

// For general search, check the public catalogue locally. Never send a query,
// document URL, workspace header or user token to the archive to look up a match.
function archiveLinks() {
  lookup ??= fetch(archive + "data/search/reading-links.json", {
    credentials: "omit",
    referrerPolicy: "no-referrer",
  })
    .then((response) => {
      if (!response.ok) throw new Error("Archive unavailable");
      return response.json();
    })
    .catch(() => {
      lookup = undefined;
      return {};
    });
  return lookup;
}

export default function ReadingLink({ readingKey, sourceUrl }) {
  const { t: tr } = useI18n();
  const [links, setLinks] = useState(null);
  useEffect(() => {
    if (readingKey || !sourceUrl) return;
    let active = true;
    archiveLinks().then((data) => {
      if (active) setLinks(data);
    });
    return () => { active = false; };
  }, [readingKey, sourceUrl]);

  const key = readingKey || links?.[sourceUrl];
  if (typeof key !== "string" || !key) return null;
  return (
    <a className="text-button reading-link" href={archive + "?doc=" + encodeURIComponent(key)}
      target="_blank" rel="noreferrer">
      {tr("Read reproduced text")}
      <ArrowUpRight size={14} aria-hidden="true" />
    </a>
  );
}
