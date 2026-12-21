# Current architecture of the EPFO RAG system

Audit of `main` at `472f6e6` (21 December 2026). Every statement below was read in the repository or measured on the
local machine unless it is marked **assumption**. Line numbers refer to that commit.

## 1. Shape of the system

| Layer | Where | What it is |
| --- | --- | --- |
| Library | `epfo/` | Retrieval, curated policy histories, answer generation, file tools |
| API | `web_api/app.py`, `web_api/workspace.py` | FastAPI; one uvicorn worker by design (state is in process memory) |
| Frontend | `frontend/src/` | React + Vite, served by FastAPI from `frontend/dist` |
| Data | `vector_store/data_index/` (Git LFS), `policy_data/`, `circular-data.json`, `ocr_updates/` | Search index, curated histories, catalogue |
| Static site | `archive/` → GitHub Pages | Circular ledger, policy catalogue, manual map; no model calls |
| Ingestion | `scripts/` | Fetch, OCR, index, curated-history tooling |
| Evaluation | `eval/` | 35 policy case sets (312 cases), a 253-question retrieval benchmark, an answer evaluation |
| Deploy | `Dockerfile`, `.github/workflows/sync_to_hf.yaml`, `deploy/runtime-assets.json` | Hugging Face Docker Space (CPU); index downloaded at build from a pinned GitHub LFS commit |

## 2. Corpus as it actually is (measured)

Read from `vector_store/data_index/faiss_index.passages.db`:

| Quantity | Value |
| --- | --- |
| Passages (FAISS vectors) | **131,176** |
| Distinct `source_pdf` values | **9,241** |
| Catalogue records (`circular-data.json`) | 9,559 (11,083 PDF links) |
| Passages added from later pages (`added_by: missing_pages`) | 40,829 |
| Manual passages (`doc_type: manual`) | 11,147 |
| Statute passages (Code on Social Security 2020, 2026 Rules and Schemes) | 2,403 |
| 1951–2005 Gazette notifications | 1,764 |
| Recruitment rules / staff regulations | 1,684 |
| Curated policy evidence pages (`policy_document_id` set) | 7,841 |
| Passages with physical PDF page provenance | 55,462 (42%) |
| Passages whose first 400 characters contain Devanagari | 9,248 (7%) |
| Passage length (characters) | median 476, 90th percentile 875 |
| Embedding model recorded in `index_info` | `intfloat/multilingual-e5-small` |
| File sizes | vectors 203 MB, passages.db 240 MB, BM25 cache 23 MB |

The figures in the brief ("8,800+ circulars, 16 manuals, 75,000 passages") are out of date: the passage count is
75% higher, mostly because of the missing-pages extension and the statute, notification and staff-rule additions.

## 3. Ingestion path

1. **Catalogue.** `scripts/fetch.py` parses the issuer's listing (`div.download-box`) and merges new records into
   `circular-data.json` without rewriting old ones (`merge`, dedupe by title keys and `_file_key`).
2. **Text.** `scripts/index_new_circulars.py` downloads each new PDF and reads it page by page: native text layer, with a
   Tesseract fallback (`epfo/tesseract.py`, English + Hindi). Older circulars came from `scripts/import_pf_circular_index.py`
   (text from the retired pf-circular project, often only the first one or two pages);
   `scripts/add_missing_pages.py` appended the missing later pages from the local offline index;
   `scripts/reread_poor_scans.py` re-read poor scans with `hin+eng`. AI transcription of scans is deliberately excluded
   (see AGENTS.md: a trial invented legal text).
3. **Chunking.** `epfo/vector_indexer.py`: `group_extracted_content_to_blocks` → `merge_spanning_table_blocks` →
   `convert_grouped_blocks_to_texts_and_metadata`, using a recursive character splitter with `CHUNK_SIZE = 800`,
   `CHUNK_OVERLAP = 150` (`epfo/config.py`). Pages added later are page-bounded passages whose first line is the title.
4. **Embedding.** `vector_indexer.encode_normalized` adds the E5 `passage: ` marker and L2-normalises; vectors go into a
   FAISS `IndexFlatIP` (exact inner product = cosine). `save_faiss_index` writes the three aligned files;
   `require_current_model` refuses an index built with another model.
5. **Sparse index.** `epfo/retriever.py` builds `BM25Okapi` over all passage texts with `_tokenize_for_bm25`
   (keeps `para 26(6)`, `wsu/2022/1`, Devanagari words) and persists it as `faiss_index.bm25.json.gz`
   (fingerprinted by corpus).
6. **Curated histories.** `policy_data/<id>/policy.json` + `sources/*.json` (per-page text), registered in
   `policy_data/registry.json`; 42 collections, 794 documents (Pages catalogue count). Relationships are typed
   `supersedes | partially_modifies | clarifies | references` and `source_checked` only when the quote is on the page
   (`epfo/policy_history.py`). `scripts/index_policy_evidence.py` copies their pages into the general index.

Metadata per passage (most frequent keys): `source_pdf`, `page_number`, `title`, `circular_no`, `date`,
`english_pdf_link`, `hindi_pdf_link`, `extraction_method`, `page_provenance`, `added_by`, `doc_type`, and for curated
evidence `policy_document_id`, `authority`, `pdf_sha256`, `evidence_status`. There is **no effective date, no
supersession flag and no paragraph identifier** on general passages; those exist only in the curated histories.

## 4. Query path (research)

`POST /api/search` → `web_api/app.py:search` (line 265):

1. `policy_router.route_retrieval(question, as_of, run_hybrid, mode, topic, named_search)` (`epfo/policy_router.py:140`).
   1. `provisions.find` answers a numbered provision in a named edition directly ("EPF Scheme 2026 paragraph 46").
   2. `policy_registry.select_policy` matches the question against each collection's `include`/`exclude` regex,
      first match in registry order.
   3. **Curated route.** `PolicyHistory` filters documents by issue date ≤ `as_of`, returns evidence pages,
      relationships, effective-date evidence, coverage and limitations; the router force-includes `source_checked`
      relationship pages and only falls back to hybrid search (filtered by regex, date and draft status, labelled
      unverified) when coverage is incomplete.
   4. **Hybrid route.** `hybrid_search` → `epfo/retriever.py:retrieve_relevant_chunks` (line 214):
      - dense: E5 `query: ` embedding, `faiss_index.search(k=40)`;
      - sparse: BM25 top 40;
      - fusion: reciprocal rank fusion, `RRF_K = 60`, keep top 20 (`TOP_N_INITIAL_RETRIEVAL`);
      - rerank: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` over the 20, **skipped** when dense and sparse agree on
        the same #1 passage (`_has_high_confidence_agreement`);
      - return top 5 (+ `currency.EXTRA_CANDIDATES` for the freshness check).
      `_policy_leads` may add possible curated matches after the first hybrid result.
   5. `named_circulars.add_named` puts the pages of a circular named by number or date first (`CircularIndex.find`).
2. `currency.build_currency` flags newer circulars among the extra candidates (hybrid route only).
3. `official_links` rewrites old-site links for display (note: it maps `epfindia.gov.in` to `epfo.gov.in`, and the
   old `site_docs` paths no longer exist there; see section 9).
4. The result is stored as a packet (15 min TTL, ≤ 50, owned by the session header).

`POST /api/answers/{packet_id}` → `answer_generator.get_llm_answer`: `bounded_prompt` packs sources into an 18,000-byte
prompt (one retry at 9,000 bytes on HTTP 413), `format_prompt` adds language and detail instructions; the model is
`openai/gpt-oss-20b` via Groq (or the Hugging Face router). The stream passes through
`citation_provenance.normalise_citation_stream` so only `[n]` markers reach the reader.

## 5. Query rewriting, decomposition, multi-hop

There is **no query rewriting, decomposition or iterative retrieval**. Multi-document reasoning is handled by
*curation*, not by retrieval: a curated collection returns the whole chain of related circulars with checked
relationships. Outside the 42 collections a question gets one hybrid pass of 5 passages.

## 6. Multilingual support

- Dense: multilingual E5 small (Hindi ↔ English cross-lingual retrieval works; measured: a Hindi question on previous
  service found the EPS 2026 Gazette page with dense and sparse agreeing).
- Sparse: Devanagari tokens are indexed separately; no transliteration or Hindi stemming.
- Reranker: multilingual mMARCO MiniLM.
- Answers: `language_instruction` asks for English or Hindi output.

## 7. Evaluation infrastructure

| Asset | Content | Status |
| --- | --- | --- |
| `eval/<policy>/cases.json` + `eval/joint_declaration/run.py` | 312 routing/evidence cases across 35 collections | Free, no LLM |
| `eval/retrieval/` (`questions.json`, `run.py`, `score.py`) | 253 questions: 160 reuse policy prompts, 78 numbered-provision lookups (56 English, 22 Hindi), 9 legacy, 6 impossible | Scorer computes doc@1, doc@5, page@1, page@5, all-pages@5, MRR@5; marked a **development set** |
| `eval/answers/` | Answer cases with `must_cite`, `must_state`, `must_not_state` regexes and `as_of` | Spends the shared Groq allowance; drafts, not expert-reviewed |

The benchmark is dominated by questions that the router sends to curated histories, where dense retrieval is not used.
There is no set that measures the *uncurated* hybrid path on multi-document questions.

## 8. Measured performance (this machine)

Intel i5-10400 (6 cores / 12 threads), 15.8 GB RAM, no CUDA GPU (Intel UHD 630), 192 GB free disk, Python 3.14.7,
PyTorch 2.14.1+cpu, FAISS with 12 OpenMP threads. Models loaded from the local Hugging Face cache (offline).

| Step | Time |
| --- | --- |
| Load E5 small / cross-encoder / index + store | 26.8 s / 4.7 s / 9.5 s (cold) |
| Query encoding | ~29 ms median |
| Exact search over 131,176 × 384 | ~18 ms median |
| First BM25 load from cache | ~7 s (once per process) |
| Cross-encoder, 20 pairs | 1.0–1.5 s warm (3.2 s first call) |
| Full hybrid retrieval, warm | 0.26–1.84 s (0.26–0.41 s when the gate skips reranking) |
| Process RSS with everything loaded | 2.66 GB |
| Passage encoding on CPU | ~12 passages/s → full re-embed ≈ 3 h |

## 9. Known limitations relevant to this study

1. **Coverage split.** ~800 documents have curated, relationship-checked histories; ~8,400 circulars rely on one
   hybrid pass with no supersession knowledge beyond `currency.py`'s "newer circular exists" hint.
2. **No temporal metadata on general passages**: only issue date (`date`, often `DD/MM/YYYY`), no effective date.
3. **Single-shot retrieval** with a small final budget (5 passages) and a small embedder (E5 small, 384 d).
4. **OCR noise**: 58% of passages lack physical page provenance; old scans are imperfect.
5. **Dead official links**: 10,831 catalogue links point at the retired `site_docs` paths (partly fixed on Pages by
   `archive/pdf-links.js`; the API's `official_links` still rewrites to a dead host).
6. **Hardware**: the Space and this workstation are CPU-only; one worker; retrieval serialised by a lock.
7. **Evaluation**: development sets tuned on, answer expectations are drafts, no inter-annotator review.
