# LatentGraphRAG: analysis and suitability

Labels: **[code]** read in the cloned source; **[paper]** reported results, taken from the repository's transcription in
`website/src/data/lgrPaper.ts` (the paper itself is an anonymous ACL ARR submission, not public, so these numbers
could not be checked against the PDF); **[estimate]** our own reasoning.

## 1. Sources examined

| Item | Value |
| --- | --- |
| Repository | https://github.com/UKPLab/Anonymous-LatentGraphRag (not moved; no de-anonymised copy found) |
| Commit | `6d3fcb4eefc0c11421dd67a4d4a9aa44aa02f5d6`, 2026-10-21, "LatentGraphRAG on RDR: package, docs, project site and new traces"; 5 commits since 2026-08-04 |
| Licence | Apache-2.0 header and notice only (file truncated); "Copyright 2026 Anonymous Authors" |
| Package | `latentgraphrag/`, ~2,140 lines of Python; the rest is a Next.js site and traces |
| Depends on | `recursive-dense-retrieval>=0.1` (RDR, commit `bc24dae`, Apache-2.0), `torch`, `numpy`; `[construction]` extra: `hipporag>=2.0.0a4` (MIT) and a manual checkout of **PropRAG, which has no licence**; `[agent]` extra: `openai>=1.40` |
| Paper | Under review (OpenReview submission #1618 per the site data); not public |

`CHANGELOG.md` describes a 0.1.0-alpha with igraph, FAISS, GritHopper and NV-Embed encoders; all of that was removed in
0.2.0 (2026-10-15). Only the 0.2.0 code is described here.

## 2. What it is

LatentGraphRAG (LGR) is a thin layer over RDR [code: `latentgraphrag/retrieval/retriever.py` imports `rdr.GlobalReadout`,
`RecursiveRetriever`, `TreeSearch`, `rdr.index.DenseIndex`, `rdr.prompts`]. RDR supplies the encoder (RDR-8B), the
recursive state update and the score readout unchanged. LGR adds:

1. **Knowledge inventories** [code: `inventory.py` `MemoryInventory`]: unique strings (`"head relation tail."` triples or
   propositions) with a list of source ids and a kind. No entities, edges, confidence or offsets. Identical strings are
   merged and their sources unioned.
2. **Extraction wrappers** [code: `construction/triples.py` → HippoRAG `OpenIE.batch_openie` (NER + triple call per
   chunk); `construction/propositions.py` → PropRAG `EnhancedOpenIE.batch_openie` (entity + proposition call per chunk)].
   Any OpenAI-compatible endpoint (`llm_base_url`), so local vLLM works. Paper models: Qwen3-Next-80B-A3B (triples),
   Qwen3.5-27B (propositions) [docs].
3. **Two independent recursive trees** [code: `LatentGraphRAG.search`/`_run`]: `TreeSearch(depth=4, branching=3,
   dedup="level")` over documents and another over memories. Each state encodes instruction + question + observed units
   ("Retrieved Context:" / "Document {i}: {text}", 512-token cap per observation). No LLM at query time. The memory tree
   never sees documents and vice versa; the "J" (joint) view puts both in one index.
4. **MMR selection in the memory tree** [code: `retrieval/search.py` `MMRTreeSearch`]: `lam*score − (1−lam)*max sim`,
   λ = 0.5, pool = 5×k.
5. **Projection to documents** [code: `retrieval/fusion.py` `project`]: memory scores mapped to source ids by `max`
   (also `sum`, `mean`, `noisy_or`, …); chunk → document by `max`.
6. **Fusion** [code: `fuse`]: CombMNZ (also CombSUM, z-score, RRF k=60, max); weights documents 1.0, memories 0.5;
   no score normalisation (both are softmax readouts).
7. **Agent** [code: `agent/react.py`]: its own ReAct loop over an OpenAI-compatible LLM (Qwen3.5-122B-A10B in the
   paper). The agent's search tool is **plain Qwen3-Embedding-8B dense search**; LGR only supplies the seed ranking.

There is **no reranker** and **no explicit graph** (no graph database, networkx or igraph). The "graph" is latent: short
text units in a dense index plus a memory → source map.

## 3. Reported results [paper]

Retrieval, R@5 / R@10 (mean of MuSiQue, BrowseComp+ pool, FanOutQA):

| Method | Mean R@5 | Mean R@10 |
| --- | ---: | ---: |
| Qwen3-Embedding-8B (single step) | 34.85 | 44.08 |
| RDR-8B root state only | 33.39 | 42.39 |
| HippoRAG 2 (reproduced) | 36.22 | 43.88 |
| PropRAG (reproduced) | 42.37 | 52.20 |
| GRITHopper-7B | 42.28 | 51.51 |
| **LGR documents only = RDR(4,3)** | **48.32** | **59.35** |
| LGR documents + triples (fused) | 49.35 | 61.01 |
| LGR documents + propositions (fused) | 49.70 | 61.44 |
| **LGR full** | **50.09** | **61.57** |

Downstream, top-10 read-only answers (Qwen3.5-122B reader), LGR full vs documents only: MuSiQue +1.10 (not
significant), FanOutQA −1.79, BrowseComp+ +3.73 (significant). Seeded ReAct: +0.73 / +0.10 / +3.13; most of the agent
gain is "good seed vs no seed" (−51% searches, −22% agent input tokens). Robustness to deleting answer-bearing units
(MuSiQue hop-level R@5): LGR full loses 1.7 points vs 19.5 for PropRAG, a well-designed experiment.

Corpus sizes: MuSiQue 11,656 passages; FanOutQA 40,209 chunks; BrowseComp+ is a **reduced pool** (evidence + 10
negatives per question), not the full corpus.

## 4. Critical assessment

1. **The gain is RDR, not the knowledge layer.** Plain RDR (documents only) lifts mean R@5 from 36–42 (graph
   pipelines) to 48.3 with no extraction at all; the full knowledge layer adds +1.8 R@5 more. Single-step RDR is below
   its own base model (33.4 vs 34.9), so the benefit comes from recursion plus an encoder trained on 4.75 M recursive
   examples that the baselines never had.
2. **Not compute-matched.** LGR runs two 8B-encoder trees (up to ~40 encodings each) plus ~4 LLM calls per chunk at
   ingestion; single-step baselines encode once. Whether the graph baselines were re-run on the same encoder is not
   stated in the repository (UNKNOWN).
3. **Tuned on the test family.** τ = 0.02 was tuned on 1,417 MuSiQue development questions; at RDR's default τ = 0.05 the
   knowledge gains shrink to +1.4–2.1. The chosen D+M fusion is not uniformly best (D+J beats it on two datasets).
4. **Missing:** latency and GPU-hours, extraction token cost, incremental updates, extraction-error analysis, larger
   corpora, comparisons with GraphRAG, RAPTOR, LightRAG.
5. **Evaluator not released**: the parity test needs a research evaluator that is not in the repository.

## 5. Feasibility questions

| Question | Answer |
| --- | --- |
| Explicit knowledge graph required? | No |
| Extra LLM inference at ingestion? | Yes for memories: ~4 calls per chunk (triples 2, propositions 2). Documents-only needs none |
| Local extraction models? | Yes, through an OpenAI-compatible server (vLLM/TGI) |
| Reuse our chunks and metadata? | Chunks yes (`build(documents={id: text}, groups=...)`); metadata ignored |
| Incremental add / delete / replace? | **Not supported**: `DenseIndex` has build/save/load only; `MemoryInventory` has no remove; rebuild needed |
| Provenance | Document or chunk id only; no page, paragraph or span anchoring; deduplicated memories credit all sources |
| Temporal / policy metadata | None in schema or search; only post-filtering of the fused ranking, or per-cutoff indices. "Supersedes" as a triple would be retrieved by similarity, never enforced |
| Scale tested | ≤ 40k chunks; our corpus is 131k passages |

## 6. Suitability for the EPFO system

**Cost for our corpus [estimate].** 131,176 passages × ~4 LLM calls ≈ 525,000 calls. At a few thousand input tokens per
call, that is on the order of 1–2 billion tokens of local LLM inference. On one H100 serving a ~27–30B model with vLLM at
a few thousand output-heavy tokens per second, that is days of GPU time, repeated whenever extraction prompts change. On
the current CPU-only hardware it is not feasible. Memories would also multiply the index: at 4096 d fp16 (8 KB per
unit) and 5–20 memories per passage, 5–20 GB of vectors.

**Fit with legal requirements.** The domain needs date cut-offs, enforced supersession, page-level citation and
replacement of outdated documents. LGR offers none of these; each would be built in this project's own layers, which
already provide them for curated collections (`policy_history.py`, the router's issue-date filter, physical-page
provenance).

**Hallucination risk.** Extraction rewrites legal text into short statements. This project has already seen a model
invent plausible legal text when transcribing scans (AGENTS.md). A triple such as "Para 68J allows advance for illness"
detached from its circular, date and conditions is exactly the kind of evidence the answer layer must not cite. Memories
could only ever be a retrieval aid that points back to the source page, never evidence.

**Licence.** Proposition extraction depends on PropRAG, which has no licence; it cannot be redistributed and its
prompts cannot be copied.

**Verdict.** Do not implement LatentGraphRAG now. Its measurable benefit over plain RDR is small (+1.8 R@5 on
general benchmarks, mixed downstream), its ingestion cost is the largest of all options, and its missing features
(dates, deletion, provenance) are the ones this domain needs most. Revisit only if (a) RDR documents-only proves
useful on our benchmark, and (b) a small pilot on one curated topic shows that propositions recover evidence RDR misses.
The robustness idea (two views so that one bad extraction does not lose the document) is worth keeping in mind.

## 7. Unknowns

The paper PDF; compute, latency and extraction cost; memories per corpus; whether baselines shared the encoder; RDR
cache behaviour for partial re-encoding; the unreleased evaluator; RDR-8B quality on Hindi and OCR noise; long-term
home of the anonymous repository.
