# Circular archive

Migrated from [pf-circular at a692839](https://github.com/gauravmeena0708/pf-circular/tree/a692839).
That repository retains the original history. Keep its existing Pages site online for old links.

Run these commands from the repository root with Python 3.11+ and Node 24.

```sh
python scripts/update_circulars.py --check
python -m scripts.build_archive
npm --prefix mcp ci
npm --prefix mcp run type-check
npm --prefix mcp test
python -m http.server 8080 --directory _site --bind 127.0.0.1
```

The local updater reads EPFO's current listing. It retains historical URLs, and checks the
alternate host if the primary listing is unavailable or incomplete. Review candidate dates,
shared references and newly attached language copies before publishing. The listing can omit
dates and divisions. A listing date alone does not establish when a rule took effect.

The Pages build reads the root catalogue and historical OCR in `archive/data/index-*.json`.
New page texts come from `ocr_updates`. The build regenerates search postings and topic
assignments together. The historical OCR can be partial. The manual bundle comes from
`pf-library/tools/build_bundle.py` and includes machine-read links and known gaps.
Only public archive assets belong under `archive/data`. The workflow publishes only `_site`.

## Deployment

1. Set GitHub Pages to GitHub Actions for pf-circulars. Run the archive workflow on main.
2. Verify index.html, explore.html, map.html and data/search/manifest.json at the new Pages URL.
3. Only then redeploy the existing MCP worker from mcp/ so its data URLs switch to the new site.
4. Preserve the old site for existing bookmarks. Disable duplicate ingestion there after cutover.

The Hugging Face workflow excludes archive, MCP and Pages files. For index changes push the
LFS commit first, then record that published SHA in the runtime manifest in a follow-up commit.
Keep issuer fetching local until access from GitHub-hosted runners has been verified.

Use the manual **Check EPFO access** workflow to test a hosted runner without modifying
the catalogue. Its output identifies the host, listing count and first PDF response.
A successful run only verifies that runner at that time.


## Policies and versions

The static catalogue is published at policies.html. It exports the registered
policy histories as public metadata through scripts/build_policy_catalogue.py.
The existing archive build creates data/policies/index.json and one JSON file
per collection. No source page bodies, local PDF paths or original PDFs are
published by this exporter.

The page includes policy/circular search, an issue-date filter, chronological
documents, recorded version labels, effective-date evidence, checked and
unverified relationships, source links, coverage notes and shareable document
links. Compiled copies are labelled and do not receive original-PDF page links.
Later issue dates never imply supersession. The issue-date cutoff also hides
later-issued retrospective instructions.

The Pages workflow rebuilds when policy_data or the registry/history code changes.
Browser rendering uses local JavaScript and CSS with no chatbot API or model call.

After building, run these from _site.

node ../archive/tests/test_policies.js
node ../archive/tests/test_policies_dom.mjs

The DOM test uses the existing frontend jsdom dependency. Install frontend
development dependencies first with npm --prefix frontend ci.


The SOP view is policies.html?view=sops. It uses sop_family, sop_role and
stated_version metadata from the same histories used by the chatbot. All-policy
view and SOP view preserve their mode in share links. Roles distinguish SOPs,
FAQs, implementation circulars, clarifications and deployment letters. The
Sources still under review panel exposes missing/undated sources separately
and does not turn announcements into dated operative evidence.

## Divisions

`divisions.html` lists every policy in the division inventories (`policy_data/division_catalog.json`, from `docs/division_policies/`) with the division that keeps it, its first and latest circular, and the time since the latest one. `scripts/build_division_register.py` writes `data/divisions.json` during the build. Dates come from the row's own cells and span of years, keeping their precision (day, month or year); a linked collection is not used for dates because it often covers more than the row. Standing rules (`nature: rule`) are shown first, longest since their latest circular; ended or replaced policies are listed but never counted. The page says that age is a prompt to check, not a finding that a rule is out of force.

## Provision lookup

The Policy hub opens on **Provisions**: every circular that cites a section of the EPF Act or the Code, or a paragraph of the EPF, Pension or EDLI Scheme, in issue order, with the cited line, its PDF page and a link to any curated history. `scripts/build_provision_index.py` reads the search index's passages (they need `git lfs pull`) and writes `archive/data/provisions.json`, which is committed because the Pages workflow checks out without LFS; rerun it after the index changes. A citation counts only when the instrument is named next to the number, or the number is one only the EPF law uses (7A, 14B, 68L) and nothing in the passage names another law; generic "the Act" or "the Scheme" is marked "Instrument inferred". A circular's own paragraphs, other schemes (MACP, ELI, ABRY), Right to Information requests and sub-paragraph numbers are left out. Citing a provision is not changing it, and the page says so.

## Policy hub topics, milestones and RTI papers

Topics and the public/internal split are assigned by rules in `scripts/archive_topics.py`, and the page says so. The filter-button counts are calculated from the data.

**Milestones** are written by hand in `scripts/hub_milestones.json`. Each one lists its circulars by file and issue date, with a phrase (`text`) copied from each. The build stops if a circular is not in the catalogue, and `archive/tests/test_explorer.js` fails if a phrase is not in that circular's text. To add a milestone, read its circulars and state only what they say; do not add claims about results.

**Right to Information papers** count as internal. Their titles often name the applicant, with or without "Shri", so the hub replaces the title and number of every paper on one person's request. Only titles about how RTI work is organised (returns, designated officers, workshops) are shown. This covers the hub page only: `data/search/catalog.json` and the Circulars page still carry the issuer's titles.

## How the rules fit together

`framework.html` traces the chain from the Preamble and Directive Principles, through the Concurrent List and the Act or Code, the Schemes and Gazette notifications, to manuals, SOPs and circulars, and links each layer to the archive's views. Its live counts come from `data/framework.json`, which `scripts/build_framework.py` writes at the end of the Pages build from the other builders' output; a link whose view is not built is hidden. The constitutional and legal wording is orientation, not legal advice, and should be reviewed by someone who knows the law before it is changed.

## Shared theme

Every page links `site.css` after its own styles. It holds the colour tokens, the
font and the `pf-header` used on all pages; a page's own stylesheet keeps only its
layout and components. Copy the header from any page when adding a new one and
mark its own link with `aria-current="page"`. In the SOP view `policies.js` moves
that mark to the SOPs link.

## Reading copies

The Policies and SOP views and the chatbot open the archive reader with
`?doc=policy/<collection>/<document>` for a policy with extracted text. The build
writes one JSON file per document under `data/policies/policy/`. The reader fetches
that file on demand. Compilation excerpts do not carry original page numbers.

For other circulars, `?doc=` takes the URL-encoded original PDF address. The
chatbot checks the public `data/search/reading-links.json` lookup in the browser.
It sends no search terms or session credentials with that request. Publish the
Pages build before deploying a chatbot version that uses these links.

The build can replace a partial archive reading with stored policy pages for the
same source URL when their physical page numbers cover the recorded total and
complete copies agree. This affects only the generated Pages files. The original
OCR records and the chatbot search index stay unchanged.

### Later pages from the offline mirror

Local OCR, new circular ingestion and the offline export read every page by
default. Use `--max-pages N` to limit a trial. Blank readings keep their position
but do not count towards the number of pages with text.

To refresh the archive supplement, set `OFFLINE_INDEX_ROOT` and run
`python -m scripts.backfill_archive --output processed_pdf_data/extra-pages.json`.
The script consults the offline index and available Tesseract rereads. It checks
the PDF path, size, modification time, page count and opening text, then screens
later pages for low confidence, lists, RTI material and personal details.
These are automatic checks and may miss errors or exclude useful pages.
Review the output before copying it to `archive/extra-pages.json`. Do not add
the offline databases or unfiltered page dumps to Git.

`python -m scripts.build_archive` applies the supplement only to matching
opening text and page counts. A new complete policy reading takes precedence.
The build lists known gaps in `_site/data/search/incomplete.json`. A missing
page never changes the number of the following page.

## Official PDF links

The catalogue keeps each circular's original address, because pages use it as the key for
reproduced text and Manual references. The retired site's addresses
(`www.epfindia.gov.in/site_docs/PDFs/Circulars/...`) now return 404, so `pdf-links.js` chooses
where a PDF button opens: the current EPFO CDN file when the link map records one, else
the Internet Archive copy, marked "archive". The map is `epfo/pdf_links.json`, shared with the
chatbot (`epfo/official_links.py`); the build writes it into `pdf-links-data.js`. It is written by
`python scripts/resolve_pdf_links.py --cache <file outside the repo>`, which accepts a
current-site file only when its size equals the local mirror copy of the old file. Run it
locally (the issuer refuses GitHub runners, and its CDN answers 429 to bursts, so the script
waits one second between requests); with a cache, a rerun only checks what is new.

## Chains and manual notes

`policies.html` draws each collection's chains of circulars joined by recorded relationships
(`chains.js`, shared rules with `frontend/src/chains.js`). Stops are in issue order, not to scale;
only a checked supersession or partial modification marks an earlier circular, and the newest stop
reads "no later change recorded", never "in force". The build also writes
`data/map/later-changes.json` (`scripts/manual_changes.py`): accounting-manual circulars that a
later curated circular states it supersedes or partly modifies, matched by issue date and reference
number; `map.html` shows them as "a later circular records a change; check both".
