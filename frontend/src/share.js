// A link that opens the workspace and asks a question again. Everything sits after "#", which
// browsers do not send to the server, so a shared question does not enter its address logs.
const PREFIX = "#ask?";
const DATE = /^\d{4}-\d{2}-\d{2}$/;

export function shareLink(
  { question, policy = "auto", topic, day, today, language },
  base = window.location.origin + window.location.pathname,
) {
  const values = new URLSearchParams({ q: question.trim() });
  if (policy !== "auto") values.set("topic", policy);
  if (policy !== "auto" && topic) values.set("subtopic", topic);
  // Today's date is left out, so the link keeps finding circulars issued later.
  if (day && day !== today) values.set("date", day);
  if (language === "Hindi") values.set("answer", "Hindi");
  return base + PREFIX + values;
}

// Returns null for anything that is not a usable question link. Unknown options fall back to defaults.
export function readShareLink(hash, catalog) {
  if (!hash?.startsWith(PREFIX)) return null;
  const values = new URLSearchParams(hash.slice(PREFIX.length));
  const question = (values.get("q") || "").trim();
  if (question.length < 3 || question.length > 6000) return null;
  const wanted = values.get("topic");
  const known = catalog.policies.find((p) => p.id === wanted);
  const subtopic = values.get("subtopic");
  const date = values.get("date") || "";
  return {
    question,
    policy: known || wanted === "hybrid" ? wanted : "auto",
    topic: known?.topics?.some((t) => t.id === subtopic) ? subtopic : "",
    day:
      DATE.test(date) && !Number.isNaN(Date.parse(date)) && date >= "1952-01-01" && date <= catalog.today
        ? date
        : catalog.today,
    language: values.get("answer") === "Hindi" ? "Hindi" : "English",
  };
}
