---
title: EPFO Institutional Knowledge & Policy Research System
emoji: 📜
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# EPFO Institutional Knowledge & Policy Research System

An intelligent Retrieval-Augmented Generation (RAG) system for querying **about 9,400 Employees' Provident Fund Organisation (EPFO) circulars (2006–2026)** **16 official statutory manuals, schemes, and acts**, and **the Code on Social Security, 2020 with its 2026 Rules and Schemes**, and **about 210 Gazette notifications and amending Acts of 1951–2005**, and **EPFO's recruitment rules and staff regulations** (136,525 indexed passages, searchable in English and Hindi), with **42 curated, dated policy histories**.

---

## Circular archive and research workspace

[Browse the archive](https://gauravmeena0708.github.io/pf-circulars/) or
[open the research assistant](https://huggingface.co/spaces/gauravmeena0708/epfo-circulars).
Both use `circular-data.json`. The static site includes keyword search, topic exploration,
manual paragraphs and links to circulars. See [the archive build guide](archive/README.md)
for local preview, MCP tests and deployment order.

## React research and office workspace

The hosted Hugging Face Space uses React + Vite and a FastAPI backend in one Docker
Space. The interface provides policy research with source/PDF inspection, 42 dated
policy histories, a policies-by-division catalog, PDF/CSV assistance, English/Hindi
drafting, PDF and Word reports and transcripts, and eight PDF utilities. It retains the existing FAISS/BM25 retrieval
and GPT-OSS configuration. Missing sources and unverified applicability remain
explicit in the interface.

```bash
# Production-equivalent local deployment
# Includes CPU Torch, Tesseract English/Hindi, and the React build.
docker build -t epfo-workspace .
docker run --rm -p 7860:7860 --env-file .env epfo-workspace
```

Open `http://localhost:7860`. `GROQ_API_KEY` (or `HF_TOKEN`) belongs in the Space secrets (or local
`.env`); it is needed for generated answers, not source review or PDF tools. An
optional personal token is kept only in browser memory for the current visit.
Uploaded files expire after 30 minutes and are isolated per browser session.

For separate frontend/backend development commands, API limits and the migration
record, see [the React workspace guide](docs/ui/react-workspace.md). The original
Streamlit interface has been removed; it remains in the Git history.

## 🌟 Features

* **Complete EPFO Corpus**:
  * **About 9,400 official circulars** spanning 2006 to 2026.
  * **16 Statutory Manuals & Schemes**: EPF & MP Act 1952, EPF Scheme 1952, EPS 1995, EDLI 1976, Compliance Manual, Pension Manual, Audit Manual, Recovery Manual, Exemption Manual, and 5-Part Manual of Accounting Procedure (MAP).
* **Hybrid Retrieval (Dense + Sparse)**:
  * **Dense Semantic Search**: FAISS index powered by the multilingual `intfloat/multilingual-e5-small`, so a Hindi question also finds English circulars.
  * **Sparse Lexical Search**: BM25Okapi for exact circular numbers, dates, section references, and statutory terms.
  * **Reciprocal Rank Fusion (RRF)**: Merges dense and sparse rankings for balanced precision.
  * **Cross-Encoder Re-ranking**: multilingual `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` re-ranks top candidates for maximum relevance.
* **React + FastAPI workspace (`frontend/`, `web_api/`)**, the hosted application:
  * Research with an evidence-date cutoff, automatic routing to curated policy histories, and numbered citations with page provenance and original-PDF inspection.
  * Streaming answers in English or Hindi through Hugging Face Inference Providers (`openai/gpt-oss-20b` on Groq by default).
  * Policy library, circular history timelines and a policies-by-division catalog.
  * PDF/CSV file assistant, office noting, eight PDF utilities, and PDF/Word exports.
* **Curated policy histories (`policy_data/`)**:
  * 42 registered policies with 780 distinct documents; relationships (supersedes, modifies, clarifies) are recorded only where the circular itself states them.
* **Checks before release**:
  * Python and frontend tests, lint and format checks run on every branch and must pass before anything is uploaded to the Space.
  * An answer evaluation checks generated answers against expected facts, citations and date limits.
* **Usage visibility**:
  * Anonymous counts of searches, answer outcomes and reader feedback (`/api/stats`); question text is recorded only with feedback.
* **Git LFS Integration**:
  * The FAISS index, SQLite passage store and BM25 cache are versioned via Git Large File Storage; the Docker build downloads them at the commit pinned in `deploy/runtime-assets.json`.

---

## 📁 Repository Structure

* `epfo/`: The library.
  * `retriever.py`, `passage_store.py`, `vector_indexer.py`: Hybrid search (BM25 + FAISS + RRF + CrossEncoder) over the index.
  * `policy_registry.py`, `policy_router.py`, `policy_history.py`, `policy_pdfs.py`: Registry-driven routing to curated policy histories, with a labelled hybrid fallback and hash-checked originals.
  * `answer_generator.py`, `citation_provenance.py`, `currency.py`: Prompting, citation markers and the check for newer circulars.
  * `document_assistant.py`, `data_assistant.py`, `pdf_utils.py`, `docx_export.py`, `pdf_export.py`: File assistant, PDF utilities and exports.
  * `usage.py`, `config.py`: Anonymous usage events and settings.
* `web_api/`: FastAPI application (`app.py` for research, policies, feedback and statistics; `workspace.py` for uploads, PDF tools and exports).
* `frontend/`: React + Vite interface, one file per page.
* `scripts/`: Circular listing and indexing (`update_circulars.py`, `fetch.py`, `index_new_circulars.py`, `import_pf_circular_index.py`), manuals (`fetch_manuals.py`, `index_manuals.py`), policy PDF extraction and verification, page backfill, division catalog build and runtime asset pinning.
* `policy_data/`: One folder per curated policy (`policy.json`, per-page `sources/*.json`), `registry.json`, and the division catalog.
* `vector_store/data_index/`: The three aligned index files, all tracked via Git LFS: `faiss_index.index` (vectors), `faiss_index.passages.db` (SQLite text and metadata) and `faiss_index.bm25.json.gz` (sparse cache).
* `tests/`, `eval/`: Python tests, per-policy retrieval cases and the answer evaluation.
* `.github/workflows/`: `tests.yaml` (every branch) and `sync_to_hf.yaml` (tests, then upload to the Space).

---

## 🚀 Setup & Installation

### 1. Prerequisites
* Python 3.8+ (tested on Python 3.12)
* **Git LFS** installed on your system.
* Node.js (for the React interface).
* System dependencies for OCR (Tesseract OCR with English and Hindi data; Poppler for the legacy pipeline).

### 2. Clone the Repository
```bash
git clone https://github.com/gauravmeena0708/pf-circulars.git
cd pf-circulars
git lfs install
git lfs pull
```

### 3. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
.\.venv\Scripts\activate   # Linux/macOS: source .venv/bin/activate
pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt        # the application
pip install -r requirements-dev.txt    # plus tests, lint and the ingestion scripts
```

### 4. Configure Environment (Optional for LLM Synthesis)
Create a `.env` file in the root directory:
```env
GROQ_API_KEY="your_groq_key"          # answers go straight to Groq
HF_TOKEN="your_huggingface_token"     # used for answers only when GROQ_API_KEY is not set
LLM_REPO_ID="openai/gpt-oss-20b"
HF_INFERENCE_PROVIDER="groq"
```
*(Note: Full hybrid search, relevance scoring, and source citations work without a token. AI answer synthesis needs `GROQ_API_KEY`, which is billed by Groq, or `HF_TOKEN`, which uses Hugging Face Inference Providers credits. With `HF_TOKEN` the app calls the Hugging Face router with `model:provider`; set `HF_INFERENCE_PROVIDER=auto` to let the router choose.)*

---

## 💻 Usage

### Run the Web Interface
```bash
python -m uvicorn web_api.app:app --host 0.0.0.0 --port 7861
npm --prefix frontend ci
npm --prefix frontend run dev -- --port 5174   # proxies /api to port 7861
```

### Run the Checks
```bash
python -m pytest -q
ruff check . && ruff format --check .
npm --prefix frontend test
npm --prefix frontend run lint
```

The same checks run on GitHub for every branch, and a push to `main` is uploaded to the Space only
after they pass.

### Query a Policy History from the Command Line
```bash
python -m epfo.policy_history --policy-name jd --as-of 2025-01-16 --query "closed establishment"
```

---

## 📊 Knowledge Base Overview

| Corpus | Scope | Passages |
| :--- | :--- | :--- |
| **EPFO Circulars Archive** | 2006 – 2026 (about 9,400 circular PDFs), including the mapped pages of curated policy documents | **119,527** |
| **Statutory Manuals & Schemes** | 16 Manuals (Acts, MAP Parts I-IV, SOPs) | **11,147** |
| **Code on Social Security & 2026 instruments** | The Code (India Code text), Social Security (Central) Rules 2026, EPF, EPS and EDLI Schemes 2026, their corrigenda and amendments, the Rs 25,000 wage ceiling (11 Gazette or India Code PDFs) | **2,403** |
| **Gazette notifications 1951–2005** | 210 G.S.R., S.O. and S.R.O. notifications and amending Acts kept in the website's `OldCirculars_Notifications` folder | **1,764** |
| **Recruitment rules & staff regulations** | 60 cadre recruitment rules and amendments, Staff Regulations 1962/2008/2025, CCA Rules 1971, Seniority Regulations 1989, residence allotment rules, delegation of powers | **1,684** |
| **Total Knowledge Base** | **Full EPFO Policy & Procedural Corpus** | **136,525** |

Counts as of 22 December 2026, after 526 listed circulars that had never been indexed, most of them issued only in Hindi, were added. The circular listing in `circular-data.json` held 9,559 entries on 22 December 2026, the latest dated 15 December 2026.

**Statutory sources: known limits and gaps** (checked 18 December 2026):

- `EPF_Scheme_1952.pdf` holds the full text of the EPF Scheme, 1952 as published on EPFO's [scheme page](https://www.epfo.gov.in/employees-provident-funds-scheme/) (640 passages). It replaced a two-page website summary on 18 December 2026. The page is web text, so these passages cite no page number. It is a consolidated text without amendment notes, and some paragraphs (26A, for example) appear in more than one wording. The Act (38 pages), EPS 1995 (48 pages) and EDLI 1976 (8 pages) are statutory texts.
- `Manual_SOP_ClaimSettlement.pdf` is not indexed. EPFO's Manuals and Guidelines page still links it, but the file returns 404 (403 from the CDN).
- The Code on Social Security, 2020 (India Code text as on 21 November 2025), the Social Security (Central) Rules, 2026, the EPF, EPS and EDLI Schemes, 2026, their three corrigenda, the two EPS amendments (G.S.R. 847(E) and 890(E)) and the wage ceiling notification S.O. 5109(E) were indexed on 18 December 2026 by `scripts/index_statutes.py`, which records each official address and SHA-256. Passages cite physical PDF pages and carry the notification date. The Gazette prints each instrument in Hindi and then English: English pages come from the PDF's text, Hindi pages from Tesseract, because the PDFs' Hindi text layer maps letters wrongly. Hindi OCR can misread numbers ("1995" read as "995"), so quote the English page. Corrigenda and amendments are separate passages: the Scheme passages show the text as first notified.
- The Gazette notifications and amending Acts of 1951–2005 that the old website kept in `Circulars/OldCirculars_Notifications` were indexed on 18 December 2026 by `scripts/index_old_notifications.py`. They were never on the circulars listing. The number and date come from the file name; the title names the amending Scheme or Act when the text states it legibly (102 of 210). Many are old scans, so every page was also read with Tesseract, which replaces the PDF's own text where it reads clearly better (346 of 625 pages). A Gazette issue prints other ministries' notices too: only runs of text about provident funds, pensions and deposit-linked insurance were kept (804 other chunks left out), and a little unrelated text and some mastheads remain. Their old-site addresses now return 404, as for most pre-2025 circulars; the files are in the local mirror.
- The recruitment rules of 60 cadres and the staff regulations on EPFO's Manuals and Guidelines page were indexed on 18 December 2026 by `scripts/index_staff_rules.py`, which reads their addresses from `docs/epfo-inventory/sources.csv`. 17 rules linked from that page return 404 (for example ACC (IS), Director (Vigilance), the engineering posts, RPFC II 2011, the 2006 EO/AO amendment); the script lists them. Passages are undated: the notification date is in the text. As for the old notifications, Tesseract replaces a page's own text only where it reads clearly better (235 of 544 pages). Some Gazette pages print a masthead in an old Hindi font that comes out as Latin letters. The blank APAR forms and the general procurement manuals on the same page are not indexed.

- 526 listed circulars that the first import had missed, most of them Hindi-only circulars of the Official Language division, were indexed on 22 December 2026 by `scripts/index_hindi_circulars.py`. Their text is mostly Tesseract readings of scans, so names, numbers and dates can be misread: check the PDF. Left out: 19 Right to Information replies, which name private applicants; passages with personal contact details; 52 unreadable pages; 19 PDFs that are not in the local mirror; and 27 listed files that are not PDFs.

`docs/epfo-inventory/` lists 535 public EPFO documents (annual reports, accounts, CBT and EC papers, manuals, historical editions, payroll files) as collection targets. They are discovery records from the official sites, not verified copies.

### Keeping the corpus current

New circulars are listed at <https://www.epfo.gov.in/circulars/> (the same page is served at
<https://pmvbry.epfindia.gov.in/circulars/>). One command brings the list and the search index
up to date:

```bash
python scripts/update_circulars.py --check    # report what is new; change nothing
python scripts/update_circulars.py            # list, read, index, commit and push
```

It adds newly listed circulars to `circular-data.json` (`scripts/fetch.py`), reads their PDFs and adds
them to the index (`scripts/index_new_circulars.py`), checks that earlier passages are unchanged,
pushes the index commit and then pins `deploy/runtime-assets.json` to it. Pushing to `main`
deploys the Space. A PDF that cannot be downloaded stays queued for the next run. Each index
update adds about 290 MB to Git LFS; `--min-pending N` waits until N circulars are queued.

This runs from a local machine because the issuer's site refuses GitHub's hosted runners (403),
so there is no scheduled workflow. On 22 December 2026 the page listed 1,944 circulars, and
none that the repository did not already hold.


## Answer evaluation

`python eval/answers/run.py` sends 31 questions through the same API the interface uses and
checks each generated answer by fixed rules: the policy chosen, the source cited, the facts
stated, and that nothing issued after the evidence date is stated. The expected facts are
drafts until reviewed; see [eval/answers/README.md](eval/answers/README.md).

## Offline search of local circulars (optional)
If you keep a local copy of the EPFO website's circulars folder, you can search its full text, including scanned pages, without a network connection. The website does not use this index.

Set `OFFLINE_INDEX_ROOT` in `.env` to the folder that holds the PDFs and `circulars.sql`, then:
```bash
python -m scripts.offline_index scan      # read text pages and queue scanned ones
python -m scripts.offline_index ocr       # Tesseract, resumable; can take hours
python -m scripts.offline_index search "closed establishment" --from 2014
```
Results do not show whether a circular was later superseded or withdrawn.

## Policy version and date histories

Hosted search supports 42 curated policy histories, registered in
`policy_data/registry.json`. They cover member matters (joint declaration, Aadhaar,
transfers, advances, bank KYC, higher pension, pension payment), employer compliance
(exemption, damages and Section 7A, ECR returns, international workers) and EPFO staff
and administrative matters (delegation, transfers, APAR, recruitment and promotion,
dearness allowance, IT norms, official language).
Research routes a question to a matching policy automatically; a policy and an
**evidence date** can also be chosen under **Research options**.
Other questions use hybrid retrieval. Missing curated coverage can use supplementary
hybrid sources, explicitly unverified for amendment and applicability.

The offline CLI remains available:
`python -m epfo.policy_history --as-of 2025-01-16 --query "closed establishment"`.
See [registered policies and how to extend them](policy_data/README.md),
[JD sources](policy_data/joint_declaration/README.md) and
[Aadhaar sources](policy_data/member_profile_aadhaar/README.md).
The histories do not certify complete legal applicability.
