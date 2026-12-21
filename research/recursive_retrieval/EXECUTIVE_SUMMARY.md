# Executive summary: Recursive Dense Retrieval and LatentGraphRAG for the EPFO system

21 December 2026. Sources: this repository at `472f6e6`; RDR at `bc24dae` (arXiv 2612.18472); LatentGraphRAG at
`6d3fcb4` (anonymous submission). Details and evidence labels are in the other reports in this folder.

## Decisions

| Question | Answer |
| --- | --- |
| Implement RDR? | **Not yet. Pilot it offline** (≈ 6 rented GPU hours). Integrate only if it beats the current pipeline *and* a CPU citation-following baseline by ≥ 5–10 points of complete evidence-set recall without hurting Hindi |
| Implement LatentGraphRAG? | **No.** Its gain over plain RDR is +1.8 R@5 on general benchmarks, mixed downstream; it needs ~525,000 LLM extraction calls for this corpus, has no date filtering, deletion or page provenance, and its proposition path depends on an unlicensed repository |
| Which first? | First the **benchmark** and a **CPU reference-following baseline**; then the RDR pilot; LatentGraphRAG last, if ever |
| What is reused? | Passage store, chunking, BM25, cross-encoder, curated histories, router, answer generation, citations, frontend, existing eval sets. RDR cannot reuse the E5 index (needs its own 4096-d vectors, ~1.1 GB) |
| Expected benefit | Unknown for this domain; cheaper upgrades (BGE-M3, a stronger multilingual reranker) may deliver much of it and must be tested alongside. On English multi-hop benchmarks RDR's chain gains ~+17 R@5 over its base model's single step; but the published tie once BM25 is added, the English-only fine-tune, and the curated route (which already handles amendment chains for ~800 documents) all reduce the likely gain here |
| Largest risks | (1) Hindi: RDR-8B's card says English only; 7% of passages are Devanagari. (2) A GPU service beside the CPU Space. (3) Benefits measured on Wikipedia bridges may not transfer to amendment chains. (4) Benchmark size (150–200 items) limits what can be shown |
| Smallest useful experiment | Review 60 of the 152 generated candidates; run arms A (current), K (citation following) and L (Qwen3-Embedding-0.6B) on CPU; then one L40S afternoon for arms C, D and F (RDR single, chain, chain + BM25) |
| Next step | Approve phase 1 (benchmark runner and item review) and phase 3 (citation index, CPU); decide on GPU rental after their results |

## What the audit found about the current system

- The corpus is larger than assumed: **131,176 passages from 9,241 files** (not 75,000), embedded with
  `multilingual-e5-small` (384 d); hybrid BM25 + dense + RRF + multilingual cross-encoder; one retrieval pass of 5
  passages; no query rewriting or iteration.
- Multi-document legal reasoning is handled by **curation**: 42 collections with checked relationships and as-of
  filtering. ~8,400 other circulars get a single hybrid pass.
- **The hybrid route's general results are not filtered by the as-of date** (only policy leads are, and they keep
  undated chunks; `policy_router.py:166`). Because `as_of` defaults to today (`web_api/app.py:64`), this matters only
  for historical questions; for "what applies now" questions the real gap is supersession and effective dates, which
  no retriever in this study models for uncurated circulars. `currency.build_currency` also measures against today,
  not `as_of`.
- 21% of circulars cite another circular by number and date (measured), so an explicit citation graph is available
  without any model.
- Measured on this machine (no GPU): warm hybrid retrieval 0.3–1.8 s; 2.7 GB RAM; a full re-embedding with E5 small
  takes ~3 h on CPU. RDR-8B cannot run here.
- Existing evaluation is extensive (312 policy cases; a 253-question retrieval set that already includes statute,
  Hindi, legacy and impossible-reference subsets and an all-pages metric; answer checks), but most items reach curated
  collections or name a provision; there is no set for multi-document retrieval on the hybrid route.

## What was produced

`CURRENT_ARCHITECTURE.md`, `RDR_ANALYSIS.md`, `LATENTGRAPHRAG_ANALYSIS.md`, `INTEGRATION_PROPOSAL.md`,
`BENCHMARK_PLAN.md`, `HARDWARE_REQUIREMENTS.md`, `RESEARCH_OPPORTUNITIES.md`, and `benchmark/` (JSON schema; tested
metrics for recall, precision, MRR, nDCG, complete-set recall and superseded-first rate; a generator that turned the
curated histories into **152 candidate items** with verified evidence pages and empty answers for expert review).

No production code was changed; nothing was installed; no model weights were downloaded.

## Prioritised plan and files (awaiting approval)

1. **As-of filtering on the hybrid route for historical questions**, before the top-k cut, and an as-of-aware
   currency check (small, independent of this study): `epfo/retriever.py` or `epfo/policy_router.py`,
   `epfo/currency.py`, tests in `tests/test_policy_router.py` and `tests/test_currency.py`.
2. **Benchmark**: `research/recursive_retrieval/benchmark/run.py`, `score.py`, reviewed `items.jsonl` (expert review of
   candidates).
3. **Backend switch** with byte-identical default: `epfo/retrieval_backends.py`, `epfo/config.py`
   (`RETRIEVAL_BACKEND`), `web_api/app.py:hybrid_search`, `tests/test_retrieval_backends.py`.
4. **Citation following (CPU)**: `scripts/build_citation_index.py`, `epfo/citations.py`, `tests/test_citations.py`.
5. **RDR pilot (GPU, rented, offline)**: `research/recursive_retrieval/rdr_service/` in its own Python 3.12 venv;
   no change to the Space.
6. Decide on production RDR (optional deep-search mode behind the switch) from the pilot's numbers.
