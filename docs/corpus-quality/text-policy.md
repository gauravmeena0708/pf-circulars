# OCR text: cleaning and correction policy

The PDF is always the authority. Text is kept in three layers, and no layer overwrites another.

| Layer | What it is | Who may change it |
|---|---|---|
| 1. Original | exactly what the text layer or OCR engine gave | nobody; a new reading is a new record |
| 2. Normalised | layer 1 after the mechanical rules below | code only, with a rule version |
| 3. Proposed correction | a change of meaning-bearing characters | a person accepts it; until then it is only a proposal |

Search may use layer 2. An answer quotes layer 2 and links to the page. Layer 3 is used only once `verified`.

## Allowed mechanically

* Unicode NFKC, except that characters are never changed inside a number;
* removing invisible and control characters, joining repeated spaces;
* removing a header or footer that repeats on at least three pages, kept in layer 1;
* joining a line to the next when it ends without punctuation and the next starts in lower case.

## Never done mechanically

Anything that touches a date, circular number, amount, rate, statutory reference, negation, "shall", "may", "must", an
eligibility condition, exception, proviso or effective date. "26.05.207" stays as read and is **flagged**, even though the
right year looks obvious. `critical_tokens` in `scripts/pdf_equivalence.py` lists these tokens: a cleaning step is valid
only if the list is the same, in the same order, before and after it.

## Better than correcting: read again

A flagged page is first read again with better settings. In the pilot, `scripts/reread_poor_scans.py` found 15 of 26 dates
exactly where the present reading found 6. If two readings agree on a value, the flag can be cleared; if they differ,
both are kept and a person looks at the page.

## Corrections

Each proposal records the document, page, original text, proposed text, reason, method and status (`proposed`,
`verified`, `rejected`), with the reviewer and time; see `corrections` in
[metadata.schema.json](metadata.schema.json).

A language model may propose, never decide. Its use is optional and off by default. This project has already seen a
trial of AI-read scans invent plausible legal text (see `AGENTS.md`), so a proposal that changes a critical token always
needs a person who has looked at the page image.

## Flags worth acting on

| Flag | Pages | Action |
|---|---|---|
| Impossible date in a Hindi scan | the 5,137 `hin+eng` pages | read again as `eng+hin` |
| Broken font characters in a text layer | 776 | read with Tesseract |
| Many unknown words | 2,663 | read again; to review if still poor |
| Under 80 characters | 258 | check for blank, picture or failed page |
| Ordinals read as digits ("11th" as "117") | not counted | flag two-digit days followed by a third digit before a month name |

The last one is dangerous because the result looks like a number. It affects all Tesseract setups in the pilot.
