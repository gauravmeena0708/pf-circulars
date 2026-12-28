# AGENTS.md

This file gives coding assistants the guidance they need to work in this repository. `CLAUDE.md` only imports it, so edit this file.

## What this is

A RAG research workspace over EPFO circulars (2006–2026) and statutory manuals. It is deployed as a single Hugging Face Docker Space (`gauravmeena0708/epfo-circulars`): a FastAPI backend (`web_api/`) serving a React + Vite frontend (`frontend/`), on top of a library package (`epfo/`).

## Commands

Run everything from the repo root.

```bash
# Install (CPU Torch first, then runtime + dev requirements)
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt        # includes requirements.txt (runtime only)

# Tests, lint and format (the same checks CI runs)
python -m pytest -q
python -m pytest -q tests/test_policy_router.py                    # one file
python -m pytest -q tests/test_policy_router.py -k "fallback"      # tests matching a name
ruff check .
ruff format .                              # CI runs: ruff format --check .

# Backend (dev port 7861 is what the Vite proxy expects)
python -m uvicorn web_api.app:app --host 0.0.0.0 --port 7861

# Frontend
npm --prefix frontend ci
npm --prefix frontend run dev -- --port 5174     # proxies /api -> 127.0.0.1:7861
npm --prefix frontend test                       # vitest run
npm --prefix frontend run lint                   # eslint
npm --prefix frontend run build

# Production-equivalent image (builds React, downloads the pinned index, serves on 7860)
docker build -t epfo-workspace .
docker run --rm -p 7860:7860 --env-file .env epfo-workspace

# Policy history CLI and retrieval/guardrail evals (no LLM involved)
python -m epfo.policy_history --policy-name jd --as-of 2025-01-16 --query "closed establishment"
python eval/joint_declaration/run.py
python eval/joint_declaration/run.py --policy-name aadhaar --cases eval/member_profile_aadhaar/cases.json

# Answer evaluation through the real API (see eval/answers/README.md)
python eval/answers/run.py --retrieval-only     # routing and sources; free
python eval/answers/run.py --case dr-2025-07    # one generated answer

# New circulars: list, read, index, commit, push (see "Keeping the corpus current")
python scripts/update_circulars.py --check

# Offline search over a local copy of the website's circulars folder (no network, no tokens)
python -m scripts.offline_index search "closed establishment" --from 2014

# Count indexed circulars whose later pages are missing (needs the offline index; changes nothing)
python scripts/add_missing_pages.py --report-only

# Re-check that every recorded original PDF still reproduces from its public URL
python scripts/verify_policy_pdfs.py
```

On Windows use the repo venv and force UTF-8 (source JSON contains Hindi OCR text; the system `python` may be the Store shim):
`PYTHONUTF8=1 .venv/Scripts/python.exe -m pytest -q`

Environment: `.env` at the root with `GROQ_API_KEY` (answers go straight to Groq) or `HF_TOKEN` (answers go through Hugging Face, used when there is no Groq key); only generated answers need one. A visitor's own `X-HF-Token` always goes to Hugging Face. Optional `LLM_REPO_ID` (default `openai/gpt-oss-20b`) and `HF_INFERENCE_PROVIDER` (default `groq`; `auto` lets the router choose). For Hugging Face, `initialize_llm` calls the router directly as `model:provider`, because the provider list `huggingface_hub` checks first can omit a provider the router still serves. Tunables are in `epfo/config.py`. Local OCR needs system Tesseract with English + Hindi data (`epfo/tesseract.py` finds the default Windows install). The index files need `git lfs pull`; three tests marked `needs_index` are skipped without them.

**Do not run the full answer evaluation casually.** It spends the same daily token allowance the live Space uses (Groq on-demand: 8,000 tokens a minute, 200,000 a day for `gpt-oss-20b`); two full runs in a day leave users without answers.

## Layout

- `epfo/` — library: retrieval (`retriever`, `passage_store`, `vector_indexer`), policy histories (`policy_registry`, `policy_router`, `policy_history`, `policy_pdfs`), `named_circulars`, answers (`answer_generator`, `citation_provenance`, `currency`), file tools (`document_assistant`, `data_assistant`, `pdf_utils`, `docx_export`, `pdf_export`), `usage`, `config`.
- `web_api/` — FastAPI app: `app.py` (research, policies, feedback, stats), `workspace.py` (uploads, PDF tools, exports).
- `scripts/` — ingestion and maintenance. Scripts import each other as `from scripts import x` (and tests do the same), so a test's monkeypatch reaches the module a script uses; do not go back to `sys.path` tricks with bare `import x`.
- `frontend/src/` — `main.jsx` holds shared state; each page's markup is its own file.
- `policy_data/`, `eval/`, `tests/`, `docs/`.

`epfo/offline_index.py` and `scripts/offline_index.py` are a separate local tool: one SQLite FTS5 file built from the PDFs under `OFFLINE_INDEX_ROOT` (set in `.env`, or `--root`). The web app does not use it (`scripts/add_missing_pages.py` reads its page texts when the search index is extended), and its database is never committed. Its results do not show whether a circular was superseded.

## Architecture

### Request flow (research)

1. `POST /api/search` (`web_api/app.py`) calls `policy_router.route_retrieval(question, as_of, hybrid_search, mode, topic)`.
2. `policy_registry.select_policy` picks a curated policy by regex (`include`/`exclude` in `policy_data/registry.json`), **first match in registry order wins**, so more specific scopes must precede broader ones. `mode` is `auto`, `hybrid` (skip curated histories), or an explicit policy id. `tests/test_citation_markers.py` and `eval/answers/cases.json` hold plain-language wordings that must keep routing correctly; add to them when changing an expression.
3. If a policy matches, `policy_history.PolicyHistory` loads `policy_data/<name>/policy.json` + `sources/*.json` (per-page text), filters documents by **issue date ≤ as_of**, and returns evidence pages, relationships, coverage and limitations. The router then force-includes `source_checked` relationship pages and effective-date evidence pages, and only falls back to hybrid search when curated coverage is incomplete. Fallback candidates must match the policy regex (and selected matter), have a known issue date ≤ cutoff, not be consultation drafts, and are labelled unverified.
4. If no policy matches, plain hybrid retrieval runs (`retriever.retrieve_relevant_chunks`): FAISS dense (multilingual E5) + BM25 (English and Hindi words) → RRF → cross-encoder rerank, with a confidence gate that skips reranking when dense and sparse agree. `currency.py` then flags newer circulars from the extra candidates; curated routes skip this because they carry their own supersession review.
5. When a question names a circular by date or number, `named_circulars.py` puts that circular's best-matching pages or passages first, marked `named_in_question`, so the model sees what it says and not only its opening lines. When sources are dropped for size, these go last; for "when was this introduced" questions the oldest curated circular is kept first.
6. The result is stored as an in-memory "packet" (15 min TTL, max 50, owned by the browser session id). `POST /api/answers/{packet_id}` streams the LLM answer from that same packet via `answer_generator.py` (18,000-byte prompt budget, one retry at 9,000 bytes on HTTP 413).

`hybrid_search` is passed as a lazy callable on purpose: curated evidence and the catalogue must work without loading embedding models or the index. Models load lazily on first hybrid query (`resources()` is `lru_cache`d).

Before routing, `epfo/spelling.py` looks for near misses of words the circulars use (`epfo/known_words.txt`, written by `scripts/build_known_words.py`). If only the corrected question matches a curated policy, it is searched and the page says so; otherwise the correction is returned as `suggestion` and shown as a "Did you mean" button. `epfo/glossary.py` gives the model the full forms of the abbreviations its sources use ("DA" is a Dealing Assistant in claims); add a wrongly expanded abbreviation there.

### Citations

The interface and the PDF/Word reports recognise a citation only as `[3]`. The model also writes `【3】`, `【3†L1-L4】`, `[1, 2]`, `[10, p. 5]` and `[1, 54(7)]`, so the answer stream passes through `citation_provenance.normalise_citation_stream`, which rewrites them and holds back a marker split across chunks. A provider failure during streaming reaches the reader as a short explanatory text, not an exception; `answer_generator.llm_error_kind` recognises those texts. Answer length "auto" (the interface's default) is resolved by the wording rules in `epfo/answer_length.py`; add a misjudged question to `tests/test_answer_length.py`. When an answer claims that no later circular changes a rule, `currency.later_change_note` adds a short note at its end, because the collection cannot show that.

A source may state a page only when `page_provenance == "physical_pdf_page"`. Text that lost its page boundaries is `document_only`. New circulars are indexed page by page; `scripts/backfill_pages.py` assigns pages to older passages by matching them to the source PDF.

### State, sessions and usage events

All state (packets, uploads, chats) is in process memory keyed by an `X-Workspace-Session` header; there are no accounts or cookies. The deployment deliberately runs **one uvicorn worker** so the limits and stores stay consistent — do not add workers or assume shared state across processes.

`epfo/usage.py` writes one JSON line per search, answer and feedback event to stdout (the Space log) and to `USAGE_LOG_FILE` if set, and keeps counts for `GET /api/stats`. It records no session, token or address. Long numbers, member ids, PANs and email addresses in typed text are masked (`usage.mask`); names are not.

`epfo/usage_store.py` keeps the events permanently in a private Hugging Face dataset. It is on only inside a Space with `USAGE_DATASET` and `USAGE_DATASET_TOKEN` (a fine-grained token that can write to that dataset only) set as secrets; question text is then recorded for every search, which the line under the question box says. It refuses a public dataset, and deletes files older than `USAGE_RETENTION_DAYS` (180), squashing the dataset's history so the text is really gone. Without it, events are lost on restart, and question text is recorded only with feedback or when `USAGE_LOG_QUESTIONS=true`. `python -m scripts.usage_report --out <file outside the repo>` lists common questions, weak spots and unhelpful answers; the report holds readers' questions, so never commit it.

### Curated policy histories (`policy_data/`)

- Adding a policy is data-only: a `policy_data/<name>/` folder plus one entry in `registry.json`. UI choices, routing and the CLI all read the registry; do not add policy-specific branches to the app, router or answer generator. The full procedure is in `policy_data/README.md`.
- `PolicyHistory.__init__` validates hard: unique document ids, `YYYY-MM-DD` dates only, `effective_from` requires `effective_date_evidence`, page numbers must be real physical PDF pages, relationship types limited to `supersedes | partially_modifies | clarifies | references`.
- Domain rules the code and tests enforce, and that edits must preserve: issue dates, effective dates and numeric versions stay distinct; a relationship is `source_checked` only when the circular itself states it and the quote was checked against the page; recency never implies supersession; missing originals stay unverified; consultation drafts are never operative evidence. Answers must not claim complete legal applicability.
- Original PDFs are **not** committed (`policy_data/**/pdfs/` is git-ignored). Each source JSON records `source_url` + SHA-256; `policy_pdfs.py` downloads on demand, accepts only a hash match, and otherwise redirects to the official URL. Documents with `compiled_copy: true` came from a compilation and offer no download.
- Collections built from the issuer's circulars table share one parametrised test: add an entry to `COLLECTIONS` in `tests/test_verified_collections.py`. `policy_data/division_catalog.json` (served by `/api/divisions`) is generated by `scripts/build_division_catalog.py`; rows link to collections via `ROW_LINKS` there. The Pages division register (`divisions.html`) is built from the same file by `scripts/build_division_register.py`.

### Search index and its deployment pin

The index is three aligned files in `vector_store/data_index/` (Git LFS): `faiss_index.index` (vectors), `faiss_index.passages.db` (SQLite text + metadata, read lazily through `passage_store.PassageStore`), and `faiss_index.bm25.json.gz` (sparse cache). The API refuses to start search if `index.ntotal != len(store)`. `passages.db` also records the embedding model (`index_info`), and loading refuses an index made with another one, because the vector sizes can match. After changing `EMBEDDING_MODEL_NAME`, run `python scripts/rebuild_vectors.py --output-dir <staging dir outside the repo>` (a few hours; it resumes). E5 needs its `query: ` and `passage: ` markers: encode passages only through `vector_indexer.encode_normalized`. Changing passage text or count means all three change; a metadata-only change (dates, pages) changes only `passages.db`.

The Space cannot hold the index (1 GB repo limit), so the Docker build downloads the three files from public GitHub LFS at the commit pinned in `deploy/runtime-assets.json`, checking size and SHA-256. Consequences:

- For a local index change: commit the files, push (LFS), then run `python scripts/fetch_runtime_assets.py --record-commit <full 40-char sha>` and commit the manifest in a **later** commit. Never push a manifest that points at a commit not yet on GitHub. Running that script with `--output` downloads all 290 MB; do not use it as a casual check.
- Much of the collection was first indexed from text that stopped after a page or two. `python scripts/add_missing_pages.py --output-dir <staging dir outside the repo>` appends what an indexed circular lacks, from the page texts of the offline index, and leaves earlier passages unchanged. Added passages have `added_by: missing_pages`, a physical page number and the circular's title as their first line. Unreadable scans, pages of figures and long name lists are skipped and counted in the report. `--reread <poor_scans.sqlite>` adds the pages that `scripts/reread_poor_scans.py` read again in Hindi and English; Right to Information papers and copy lists are dropped from those. Do not add AI-transcribed scans: a trial invented plausible legal text.
- The Code on Social Security 2020 and its 2026 Rules, Schemes and amendments were added by `python scripts/index_statutes.py --pdf-dir <folder> --output-dir <staging dir outside the repo>`. Its `SOURCES` list holds each official address and SHA-256; to add a later amendment, add an entry and rerun (sources already indexed are skipped). Hindi Gazette pages are read with Tesseract because their text layer maps letters wrongly.
- The 1951–2005 Gazette notifications and amending Acts in the mirror's `Circulars/OldCirculars_Notifications` were added by `python scripts/index_old_notifications.py --output-dir <staging dir outside the repo>` (reads `OFFLINE_INDEX_ROOT`; `--page-cache <file>` keeps the slow Tesseract readings between runs). It keeps only text about provident funds and pensions, because a Gazette issue carries other ministries' notices.
- Recruitment rules and staff regulations were added by `python scripts/index_staff_rules.py --pdf-dir <folder> --output-dir <staging dir outside the repo>`, which takes their addresses from `docs/epfo-inventory/sources.csv`; titles that the inventory has shifted by a row are fixed in the script.
- Listed circulars that the first import missed (it followed only the English PDF link) were added by `python scripts/index_hindi_circulars.py --page-cache <file> --output-dir <staging dir outside the repo>`. It uses the offline index's page texts and reads old-font text layers and poor scans again with Tesseract (Hindi data needed; set `TESSDATA_PREFIX` if it is not system-wide). Right to Information replies and passages with personal contact details are left out: keep it that way.
- Hindi scans were first read with Tesseract's languages as `hin+eng`, which drops digits from dates (`26.05.207`); always use `eng+hin`. `python scripts/reread_poor_scans.py --hindi` reads those pages again into a separate file, and `python scripts/replace_hindi_readings.py --output-dir <staging dir outside the repo>` replaces the passages made from the old readings. Unlike the scripts above it removes passages, so later passage ids shift.
- Adding curated policy pages to the index: `python scripts/index_policy_evidence.py --index-dir vector_store/data_index --output-dir <staging dir outside the repo>`, check the ingestion report (original rows unchanged, ids aligned), then copy all three artifacts over.

### CI and deployment

- `tests.yaml` runs on every branch push and pull request: ruff check and format check, pytest, then eslint, vitest and the frontend build. It checks out without LFS.
- `sync_to_hf.yaml` runs on push to `main`: it calls `tests.yaml` first and uploads to the Space only if that passes. The upload excludes `vector_store/`, refreshes the manifest for the pushed commit, and deletes files from the Space that no longer exist here. **Pushing to `main` is a production deploy.**

### Keeping the corpus current

`python scripts/update_circulars.py` is the whole update (`--check` reports only; `--no-push` stops after local commits). It must run on `main` with a clean tree, from a machine that can reach the issuer's site: GitHub's hosted runners get 403 from it, so there is no scheduled workflow and none should be re-added without re-testing that. Steps:

1. `scripts/fetch.py` reads the listing at https://www.epfo.gov.in/circulars/ (same page at https://pmvbry.epfindia.gov.in/circulars/; every entry is a `download-box` div in the HTML) and merges circulars not already held into `circular-data.json`. It never removes or rewrites existing records, because the page lists only part of the archive; duplicates are detected by title and PDF file name, since the URLs differ from the older `site_docs` links.
2. `scripts/index_new_circulars.py` takes records with a new-site PDF link that have no text record in `ocr_updates/index-*.json`, downloads and reads them page by page (native text, Tesseract fallback), writes the text records and runs `scripts/import_pf_circular_index.py`. It then checks that earlier passages are unchanged and the three files are aligned, restoring them otherwise. Failed downloads are not recorded, so they are retried next run.
3. The index commit is pushed, then `deploy/runtime-assets.json` is pinned to it and pushed.

The retired site's PDF addresses (`www.epfindia.gov.in/site_docs/...`) return 404. Records keep them, because they are keys elsewhere; `epfo/official_links.py` (chatbot links and original-PDF downloads) and the Pages views (`archive/pdf-links.js`) open the current EPFO CDN file recorded in `epfo/pdf_links.json` (written by `scripts/resolve_pdf_links.py`, which matches by size against the local mirror; it also covers the curated histories' `source_url`s; `python -m scripts.recover_official_urls links` adds files verified by SHA-256, and an entry that is a full address is a file only the site's own host serves, because the CDN and `pmvbry.epfindia.gov.in` hold different files) or else the Internet Archive copy; downloads still check the recorded SHA-256.

The importer compares new-site links in full: that site reuses file names such as `161.pdf` across upload folders, whereas a file name identified a circular on the retired site.

### Frontend

`frontend/src/main.jsx` holds the `App` component with the state shared between pages (question, result, answer stream, selected policy). Markup is in `Layout.jsx` (sidebar, top bar, page heading), `ResearchComposer.jsx`, `ResearchResults.jsx`, `AnswerFeedback.jsx`, `HistoryPage.jsx`, `LibraryPage.jsx`, `Timeline.jsx`, `Divisions.jsx` and `Workspace.jsx` (file assistant, PDF tools, settings). `ChainDiagram.jsx` draws a policy's chains of linked circulars and `EvidenceStrip.jsx` the per-source chips under an answer; the chain rules live in `frontend/src/chains.js` and, for the Pages site, `archive/chains.js`: change both together (a later issue, or an unresolved link, never marks a circular as changed). `client.js` wraps the API and holds the in-memory session id and optional personal HF token (never persisted). Colours and the font are the variables at the top of `style.css`, the same palette as `archive/site.css`: use them instead of new fixed colours, and change both together. `share.js` builds and reads the "Share question" links (`#ask?q=…`): the question stays after `#` so that it never reaches the server's address logs, and opening a link asks the question once. UI strings go through `i18n.js` / `messages.hi.js`: a new string needs a Hindi entry there. FastAPI serves `frontend/dist` at `/` only if it exists, so the API can run without a build.

## Further reading

- `docs/ui/react-workspace.md` — API limits, session rules and deployment verification (a dated log; the Streamlit rollback it describes no longer exists).
- `policy_data/README.md` and each `policy_data/<name>/README.md` — source coverage, verified relationships and known gaps per policy.
- `eval/answers/README.md` — what the answer evaluation checks and what a failure means.
- `docs/division_policies/` — per-division topic inventories behind the division catalog.
