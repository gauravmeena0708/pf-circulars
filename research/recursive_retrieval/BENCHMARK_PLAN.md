# Benchmark plan

Goal: decide, with evidence from EPFO documents, whether recursive retrieval (RDR) or knowledge memories (LatentGraphRAG)
retrieve more *complete and applicable* evidence than the current hybrid pipeline, at what cost.

## 1. What already exists and will be reused

| Asset | Use here |
| --- | --- |
| `eval/retrieval/questions.json` (253) + `run.py` + `score.py` | Single-evidence and numbered-provision questions; keep as a regression set |
| `eval/<policy>/cases.json` (312) | Routing and evidence; regression only |
| `eval/answers/` | Answer-level checks (`must_cite`, `must_state`, `must_not_state`, `as_of`); spends the Groq allowance, so run once per finalist, not per arm |
| Curated histories (`policy_data/`, 152 source-checked amend/supersede/clarify relationships) | **Gold multi-document evidence sets** (see §3) |
| `research/recursive_retrieval/benchmark/` | `schema.json`, `metrics.py`, `make_candidates.py`, `candidates.jsonl` (152 candidates), `test_benchmark.py` |

The existing sets mostly measure the *curated route*, where dense retrieval is not used. This study needs questions
answered through the **hybrid route** (`mode="hybrid"`), which is what ~8,400 uncurated circulars depend on.

## 2. Arms

All arms share: the passage store and chunking, the final evidence budget (5 passages to the answer model; recall is
also measured at 10 and 20), the answer prompt and model, and the same question set. **The as-of cut-off is applied
before each arm's top-k cut** (exclusion at search time for dense and BM25, `exclude=` at every state for RDR), never
as a post-filter that would leave some arms with fewer than k hits.

| Arm | Retrieval | Needs |
| --- | --- | --- |
| A | Current pipeline, unchanged (`retrieve_relevant_chunks`, hybrid route) | — |
| A′ | A without the confidence gate, rerank always | — |
| B0 | Qwen3-Embedding-8B single step, dense only (isolates the encoder against C) | GPU, new 4096-d index |
| B | Qwen3-Embedding-8B single step + existing BM25 + RRF + cross-encoder (compare with F) | GPU |
| C | RDR-8B single step (dense only) | GPU, RDR index |
| D | RDR-8B chain, depth 4 | GPU |
| E | RDR-8B tree RDR(4,3) | GPU |
| F | D fused with BM25 by RRF, then the existing cross-encoder | GPU |
| G–I | LatentGraphRAG with triples / propositions / both | GPU + LLM extraction (**deferred**, §6) |
| J | Best of D/F with as-of exclusion at every state and supersession demotion from a relationship table. Curated relationships are also the source of many benchmark items, so J must be scored only on items whose relationships were held out of its table | GPU |
| **K** | **CPU baseline: A + reference following.** Take the top passages, extract cited circular numbers/dates (`named_circulars`), fetch those circulars' pages (backward hop), and fetch circulars that cite the top results (forward hop, from a reverse citation index built once) | CPU only |
| L | Qwen3-Embedding-0.6B (multilingual, cheap) in place of E5 small, otherwise A | CPU (slow to index) or small GPU |
| M | BGE-M3 (multilingual dense + lexical, long context) in place of E5 small | small GPU |
| N | A with a stronger multilingual reranker (bge-reranker-v2-m3 or Qwen3-Reranker) | CPU slow / small GPU |
| O | A with parent expansion (all pages of each retrieved circular) and field-boosted BM25 (title, number, date) | CPU |

K exists because 21% of circulars cite another circular by number and date (measured), and an amendment usually
cites what it amends. If K recovers most of what D/F recover, recursion is not worth a GPU service. Measure K's oracle
first: the share of gold evidence pairs whose citation is parseable and resolvable in the corpus. M, N and O test
whether cheaper upgrades deliver the gain RDR promises.

**Quality-matched vs compute-matched.** Report each arm's encoder passes and latency. Compare D (4 passes) against
B with a query expanded to 4 variants, and E (≈ 23–40 passes) against B with top-200 reranking, so that "more compute"
is not mistaken for "better method".

## 3. Dataset

Target 150–200 items in the schema of `benchmark/schema.json`:

| Category | Count | Source |
| --- | ---: | --- |
| Amendment / partial modification | 35 | curated relationships (102 candidates) |
| Supersession, date-dependent (asked before and after the change) | 30 (15 pairs) | curated `supersedes` (33 candidates) |
| Multi-document (clarification + base instruction) | 15 | curated `clarifies` (17) |
| Multi-hop (scheme paragraph → circular → later circular) | 20 | drafted by a domain expert |
| Exception to a general rule | 15 | expert |
| Single document | 20 | from `eval/retrieval` |
| Hindi / mixed | 20 | translations by a bilingual reviewer of items above, plus Hindi-only circulars |
| Conflicting or ambiguous instructions | 10 | expert |
| Unanswerable (no circular exists by `as_of`; out-of-scope) | 15 | expert + impossible paragraph numbers |

**Selection bias.** Items mined from curated relationships over-represent topics already curated (SOPs, staff
matters). At least half of the multi-document items must come from expert-drafted questions on uncurated topics, and
results must be reported separately for mined and drafted items. Decisions should not rest on the first 60 reviewed
items alone; use them for the go/no-go on GPU rental only.

**Procedure.** `make_candidates.py` proposes items from checked relationships with verified evidence pages and an empty
answer. A reviewer rewrites the seed question in plain language **without naming the circulars** (otherwise the
named-circular lookup answers it), writes the expected answer from the pages, confirms the evidence set, adds any
alternative set (Hindi copy, consolidation), and sets `verification: verified`. A second reviewer checks 20%; report
agreement. No model-written answer is ever marked verified. Freeze the set (hash it) before running any arm; tune only on
a separate 30-item development split.

**Contamination.** Curated relationships were found by people reading the same circulars. That is fine for gold
evidence but means curated-route arms would be trivially perfect: run all arms in `mode="hybrid"`.

## 4. Metrics

Implemented in `benchmark/metrics.py` (tested):

- Document and page Recall@5/10/20; Precision@5; MRR@10; nDCG@5/10/20 (binary relevance, each page counted once).
- **Complete evidence-set recall@k**: every required item (or every item of an alternative set) in the top k.
- **Superseded-first rate@5**: a superseded document ranks above all required documents.
- Unanswerable: empty result (only meaningful for arms with a threshold).

Per-category breakdowns (multi-hop success = complete-set recall on `multi_hop` items; temporal accuracy = complete-set
recall on `supersession` + `date_dependent`).

Answer level (finalists only, through `eval/answers` checks, plus human grading of a sample): answer correctness,
citation correctness (every cited source supports its sentence), citation completeness (all required documents cited),
incorrect legal applicability (cites a superseded or not-yet-issued instruction as current), abstention on unanswerable.

Cost: encoder passes per query, retrieval latency p50/p95, end-to-end latency, peak GPU memory, indexing time,
extraction tokens.

## 5. Statistics

150–200 items give wide intervals. Use paired bootstrap (10,000 resamples) over questions for every A-vs-X difference
and report 95% intervals; McNemar's test for complete-set recall. Treat differences under ~5 points as inconclusive at
this size. Report per-category results but do not claim category-level significance.

## 6. Order of work

1. Review 60 candidates into verified items (expert time, no compute). Build the runner adapter (§7).
2. Run A, A′, K, L on CPU. If K closes most of the gap on amendment/supersession items, stop here and integrate K.
3. Rent one L40S for ~6 hours: encode with Qwen3-Embedding-8B and RDR-8B; run B, C, D, E, F, J.
4. Only if D/F beat A and K by a clear margin (≥ 5–10 points complete-set recall) and Hindi items do not regress:
   answer-level evaluation of the best two arms.
5. LatentGraphRAG (G–I) only if 4 succeeds, on one topic's documents first, with a local extraction model.

## 7. Runner

Extend rather than rewrite: a `benchmark/run.py` that loads items, calls a `retrieve(question, as_of, k)` function per
arm (see INTEGRATION_PROPOSAL.md §3), writes JSON lines `{id, arm, hits: [{doc, url, page, score}], timings}`, and a
`score.py` that applies `metrics.score_item` and `summarise`. Arm A maps passage metadata to `doc` (`policy_document_id`
or `source_pdf`), `url` (`english_pdf_link`/`source_url`) and `page` (`page_number` when `page_provenance` is physical).
GPU arms run in a separate environment and write the same file format; scoring stays CPU-only.

## 8. Threats to validity

Small sample; reviewer bias from curated histories (questions about topics we already curated); OCR noise affecting
some arms more; RDR's English-only fine-tune vs Hindi items; instruction wording sensitivity (fix instructions before
the test split); the as-of filter implemented differently across arms.
