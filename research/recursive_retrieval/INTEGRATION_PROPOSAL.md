# Integration proposal

Principles: modular, reversible, no new database or framework, production untouched until an arm wins on the EPFO
benchmark. Nothing here has been implemented in production code.

## 1. Where recursion would sit

```
question ──► policy_router.route_retrieval
               ├─ numbered provision ─► provisions.find                      (unchanged)
               ├─ curated policy      ─► PolicyHistory (dated, checked)       (unchanged)
               └─ hybrid route        ─► retrieval backend  ◄── NEW: selectable
                                           baseline | ref_hop | rdr_chain | rdr_tree | temporal_rdr
                                         then named_circulars.add_named, currency.build_currency (unchanged)
```

Recursion is only relevant to the hybrid route. The curated route already returns whole amendment chains with checked
relationships; replacing it with learned retrieval would lower its guarantees.

## 2. Recommendation on RDR's role

- **Do not replace** E5 + BM25 + cross-encoder: RDR is English-only by its card, is weaker than its base model at single
  steps on several suites, and tied with a dense model once BM25 was added in the authors' own agent experiment.
- **Complement, as an optional deep-search mode**, only if the benchmark shows a clear gain: the user ticks "search
  related circulars" or the router detects an amendment/history question ("amended", "superseded", "as on", "still
  applicable", "history of"), which `policy_router` already partly recognises for curated topics.
- **Adaptive triggering** later: run the cheap path; trigger recursion when the top results cite other circulars, the
  cross-encoder margin is small, or retrieved documents disagree on dates.

## 3. Retrieval backend interface

New module `epfo/retrieval_backends.py` (proposal):

```python
class RetrievalBackend(Protocol):
    name: str
    def retrieve(self, question: str, as_of: date, k: int) -> list[dict]: ...
        # each dict: text, metadata (as today), score, and optional "trace" (states, hops) for inspection

BACKENDS = {"baseline": HybridBackend, "ref_hop": ReferenceHopBackend, "rdr_chain": RDRBackend, ...}
```

- `HybridBackend` wraps today's `retrieve_relevant_chunks` without change, including the `extra` candidates that
  `currency.build_currency` uses (the interface returns ranked hits beyond k, or takes `extra`).
- `score` has no fixed meaning today (cosine, RRF or cross-encoder logit depending on the confidence gate); backends
  that combine or threshold scores must use ranks or recompute a single score.
- `web_api/app.py:hybrid_search` picks the backend from `config.RETRIEVAL_BACKEND` (default `baseline`), so the default
  behaviour and every existing test stay the same.
- The benchmark runner calls the same interface; ingestion, answer generation and the frontend are untouched.
- `as_of` moves into the backend so date exclusion can happen inside recursion (today the hybrid route filters dates
  only for leads; general hybrid results are not date-filtered, which is itself a finding worth fixing separately).

## 4. Backends

**`ref_hop` (CPU, first to build).** After baseline retrieval: parse circular numbers and dates cited in the top
passages with a **new citation parser** (`named_circulars.names_number` only tests whether a *known* number appears,
and `named_dates` caps at six dates and also picks up a circular's own header date, so neither extracts citations),
resolve them to catalogue records, fetch those circulars' best pages through `CircularIndex`, and fetch circulars that *cite* the top results from a reverse citation table built at index time
(`scripts/build_citation_index.py` → a small SQLite table beside `passages.db`: citing source → cited number/date).
Drop anything issued after `as_of`. Cap fan-out from hub circulars that are cited by hundreds of others, and ignore
self-references and forwarding letters. Rank hop results by their own rule (e.g. citation direction and date) rather
than only by the cross-encoder, which favours literal overlap with the question and can demote a short corrigendum or
amending letter. Cost: a parse, a few SQLite lookups and one extra rerank, plus OCR losses in citations, which should be
measured (oracle: how many cited circulars exist in the corpus and are resolvable).

**`rdr_chain` / `rdr_tree` (GPU, only after the pilot).** An adapter implementing RDR's `Index` protocol over the
passage store (texts from `PassageStore`, vectors from a separate `rdr_index/` fp16 file), `exclude=` positions issued
after `as_of`, `groups` = `source_pdf` for document pooling. Served from a GPU endpoint (one small FastAPI process with
the encoder); the Space calls it over HTTP with a timeout and falls back to `baseline`. Fused with BM25 by RRF, then the
existing cross-encoder.

**`temporal_rdr`.** `rdr_chain` plus: exclusion by issue date at every state, demotion of documents a curated
relationship marks as superseded at `as_of`, and a currency check on the result (reuse `currency.build_currency`).

**`latent_graph_rag`.** Not proposed now.

## 5. Proposed file changes (for approval; none made)

| Phase | File | Change |
| --- | --- | --- |
| 1 | `research/recursive_retrieval/benchmark/run.py`, `score.py` | Runner and scorer over `metrics.py` (research only) |
| 1 | `research/recursive_retrieval/benchmark/items.jsonl` | Reviewed items (expert work) |
| 2 | `epfo/retrieval_backends.py` | Protocol, `HybridBackend` wrapper, registry |
| 2 | `epfo/config.py` | `RETRIEVAL_BACKEND = os.environ.get(..., "baseline")` |
| 2 | `web_api/app.py` | `hybrid_search` delegates to the configured backend; passes `as_of` |
| 2 | `tests/test_retrieval_backends.py` | Baseline equivalence test (same results as today) |
| 3 | `scripts/build_citation_index.py`, `epfo/citations.py` | Reverse citation table and `ReferenceHopBackend` |
| 3 | `tests/test_citations.py` | Parsing and date-exclusion tests |
| 4 (only if the pilot wins) | `research/recursive_retrieval/rdr_service/` | GPU endpoint and RDR index builder, isolated venv (Python 3.12) |
| 4 | `epfo/retrieval_backends.py` | `RDRBackend` (HTTP client with fallback) |
| 4 | `requirements*.txt` | No change for the Space; RDR dependencies live only in the GPU service |

No change to ingestion, chunking, the passage store, the curated histories, answer generation, citations or the
frontend in phases 1–3. Phase 2 must produce byte-identical search results with the default backend.

## 6. Dependency changes

Phases 1–3: none. Phase 4: `recursive-dense-retrieval==0.1.0` (pin the commit), `torch` with CUDA, `transformers`,
`sentence-transformers<7` in the GPU service only. Weights: `UKPLab/RDR-8B` (16 GB), optionally
`Qwen/Qwen3-Embedding-8B` (16 GB) for arm B.

## 7. Risks and reversibility

Each phase is behind a config switch whose default is today's behaviour. The GPU service is optional; its failure
falls back to baseline. The RDR index is a separate artefact and does not touch the LFS index or the runtime manifest.
