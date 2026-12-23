import { afterEach, beforeEach, describe, expect, test, vi } from "vitest";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import ShareQuestion from "../src/ShareQuestion.jsx";
import { I18nProvider } from "../src/UiLanguage.jsx";
import { readShareLink, shareLink } from "../src/share.js";

const BASE = "https://example.org/";
const catalog = {
  today: "2026-12-23",
  policies: [{ id: "jd", topics: [] }, { id: "delegation", topics: [{ id: "pid" }] }],
};
const roundTrip = (values) =>
  readShareLink(new URL(shareLink({ today: catalog.today, ...values }, BASE)).hash, catalog);

describe("share links", () => {
  test("keep the question, in Hindi and with symbols, out of the part sent to the server", () => {
    const question = "क्या 50% & more #tags + ब्याज?";
    const link = new URL(shareLink({ question }, BASE));
    expect(link.search).toBe("");
    expect(link.pathname).toBe("/");
    expect(readShareLink(link.hash, catalog).question).toBe(question);
  });

  test("carry chosen options, and leave out today's date", () => {
    const options = { question: "Who approves this?", policy: "delegation", topic: "pid", day: "2020-01-17", language: "Hindi" };
    expect(roundTrip(options)).toEqual(options);
    expect(shareLink({ question: "abc", day: catalog.today, today: catalog.today }, BASE)).toBe(BASE + "#ask?q=abc");
  });

  test("fall back to defaults for unknown options and ignore unusable links", () => {
    expect(readShareLink("#ask?q=abc&topic=nope&subtopic=x&date=2030-01-01&answer=French", catalog)).toEqual({
      question: "abc", policy: "auto", topic: "", day: catalog.today, language: "English",
    });
    for (const hash of ["", "#source-1", "#ask?q=ab", "#ask?topic=jd", "#ask?q=" + "x".repeat(6001)])
      expect(readShareLink(hash, catalog)).toBeNull();
  });
});

describe("share button", () => {
  const original = navigator.clipboard;
  const clipboard = (writeText) => Object.defineProperty(navigator, "clipboard", { value: { writeText }, configurable: true });
  const button = () => fireEvent.click(screen.getByRole("button", { name: "Share question" }));
  beforeEach(() => render(<I18nProvider><ShareQuestion link={BASE + "#ask?q=abc"} /></I18nProvider>));
  afterEach(() => Object.defineProperty(navigator, "clipboard", { value: original, configurable: true }));

  test("copies the link and says so", async () => {
    const write = vi.fn().mockResolvedValue();
    clipboard(write);
    button();
    await waitFor(() => expect(screen.getByText("Link copied")).toBeTruthy());
    expect(write).toHaveBeenCalledWith(BASE + "#ask?q=abc");
  });

  test("shows the link when copying is blocked", async () => {
    clipboard(vi.fn().mockRejectedValue(new Error("blocked")));
    button();
    await waitFor(() => expect(screen.getByLabelText("Link to this question").value).toBe(BASE + "#ask?q=abc"));
  });
});
