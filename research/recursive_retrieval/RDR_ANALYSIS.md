# Recursive Dense Retrieval (RDR): analysis and integration feasibility

Labels: **[code]** read in the cloned source; **[card]** Hugging Face model card / `config.json`; **[paper]** arXiv
2612.18472 v1 (read as HTML through a summarising fetch: recheck exact cells before quoting externally);
**[estimate]** our own reasoning. Nothing was installed or run and no weights were downloaded.

## 1. Sources examined

| Item | Value |
| --- | --- |
| Repository | https://github.com/UKPLab/RecursiveDenseRetrieval (no redirect) |
| Commit | `bc24dae9d528a87b80374381304e6244c49150c2`, 2026-12-17 |
| Package | `recursive-dense-retrieval` 0.1.0, imported as `rdr` (do not confuse with the unrelated PyPI package `rdr`) |
| Paper | arXiv 2612.18472 v1, 11 Dec 2026 (Erker, Paul, Yadav, Reimers, Glavaš, Gurevych), 34 pages |
| Model | `UKPLab/RDR-8B`, full fine-tune of `Qwen/Qwen3-Embedding-8B` |
| Licences | Code Apache-2.0 (trainer parts MIT, from GritLM); weights Apache-2.0; base model Apache-2.0 |
| Dependencies | Python ≥ 3.10 (classifiers 3.10–3.13), `torch>=2.3`, `sentence-transformers>=3.0,<7`, `transformers>=4.51.1`, `numpy`, `tqdm`; extras `faiss-cpu`, `datasets`, `mcp`. No lock file |

Note: this project's venv is Python 3.14, outside the package's tested range; an isolated venv would be needed.

## 2. The model [code, card, paper]

- Qwen3 architecture, 36 layers, hidden 4096, ~8 B parameters, bf16 weights ~16 GB; last-token pooling, L2-normalised,
  **4096-dimensional** output. Query/state length up to 4096 tokens.
- Trained with InfoNCE (τ 0.02, one hard negative, GradCache) for one epoch on **Recursive Retrieval Worlds** (4.75 M
  rows: 43% multi-hop QA, ~22% "recovery" supervision, ~1.7 M LLM-generated constructed samples). **RRW is not
  released.** Training used 32×A100.
- **Language: the model card states English text only.** The base model claims 100+ languages; whether RDR-8B keeps
  Hindi ability is untested and plausibly degraded.

## 3. How it works [code]

**State.** `rdr/types.py` `State`: level, parent, ordered `path` of observed documents, role, top-200 candidate ids and
cosines, path score, optional text/embedding. A state is fully defined by (instruction, question, observed documents);
it is rendered to text and re-encoded. No recurrent hidden state.

**Encoding** (`rdr/prompts.py` `StateRenderer.render`). Multi-hop preset:

```
Instruct: Retrieve the first document needed to begin answering this multi-hop question.
Query:{question}
```

then, at level ≥ 2:

```
Instruct: Given the question and the documents already retrieved, retrieve the next document needed to continue answering it.
Query:{question}
Document 1: {d1}
Document 2: {d2}
```

Each observed document is capped at 512 tokens. **Documents are encoded once, as raw text, without conditioning on
the state** (`DenseIndex.build` → `Encoder.encode_documents`). Only query states are re-encoded.

**Search strategies** (`rdr/search/strategies.py`, `engine.py`), all level-synchronous and batched:

| Strategy | Shape | Encoder passes per query |
| --- | --- | --- |
| `DenseSearch` | single step | 1 |
| `ChainSearch(depth=4)` | follow the best document each step | 4 |
| `BreadthSearch(width=m)` | root + m children | 1 + m |
| `TreeSearch(depth=4, branching=3)` (default) | each state expands its 3 best | ≤ 40 (≈ 23 realised with level dedup, per a code docstring) |
| `BeamSearch(W, H)` | MDR/BeamDR style | ≤ 1 + (H−1)W |
| `DocAsQuerySearch` | children reuse document vectors | 1 |

**Readout** (`rdr/readout/global_readout.py`): per-state sparse softmax over top-200 cosines (τ 0.05), averaged within
each level, levels weighted equally. Documents never selected for expansion can still rank. Many alternatives (RRF,
CombMNZ, path readouts) can be read from the same stored traversal without re-encoding.

**Deduplication**: `dedup="level"` blocks documents selected at earlier levels and merges identical proposals.
**Stopping**: fixed depth only; no adaptive or confidence-based stopping. **Inspection**: `traverse(keep_text=True)`
returns every state's text, path and candidates.

## 4. Answers to the brief's questions

| # | Question | Answer |
| --- | --- | --- |
| 1 | Difference from base model | Full fine-tune on RRW for recursive (question + observed documents) → next-document retrieval; same size and dimensions |
| 2 | Encoding | Instruction + question + observed documents (≤ 512 tokens each) in one query string; documents raw |
| 3 | States | `State`/`Traversal` dataclasses (above) |
| 4 | Chain / breadth / tree | Implemented; fixed geometry |
| 5 | Aggregation | Level-balanced average of per-state sparse softmax (default); RRF etc. available |
| 6 | Duplicates | Level dedup and proposal merging (multi-hop default); none for single-hop protocol |
| 7 | Stopping / adaptive depth | **Not supported** |
| 8 | Inspect states | Yes, `Traversal` objects |
| 9 | Reuse an existing index | **Not our existing index**: it needs RDR-8B's own 4096-d document vectors. An RDR index, once built, is reused across all steps and queries |
| 10 | FAISS / custom store | Default exact torch matmul; optional `FaissIndex` (approximate indexes "have not been evaluated with RDR"; keeps a duplicate fp32 copy); any store implementing the `Index` protocol |
| 11 | Keep BM25 and reranker | Not in the library; must be fused outside (feasible because `search()` returns ranked hits) |
| 12 | Metadata filters | Exclusion list only (`exclude=` positions, applied at every state); no include predicate |
| 13 | Smaller dims / quantisation | bf16 weights, fp16 index; **no Matryoshka, int8, ONNX or GGUF support or evaluation** for RDR-8B |
| 14 | Hindi / bilingual | **Unknown; card says English only** |
| 15 | Batching / parallelism | Yes: query batches, multi-GPU replicas, overlapped encode/search. REPRODUCE.md recommends an 80 GB GPU; CPU "works slowly" |

**Reusable directly**: the search engine, readouts and traversal inspection (if we adopt RDR-8B vectors).
**Needs adapters**: an `Index` implementation over our passage store (texts + vectors + exclude-by-date), fusion with
BM25 and the cross-encoder, mapping passages → circulars (`groups`). **Needs substantial work**: date-aware filtering at
every state (only a blacklist exists), adaptive depth, Hindi validation, CPU deployment.

## 5. Reported results [paper]

Multi-hop, R@5:

| Configuration | MuSiQue | BrowseComp+ | FanOutQA | FRAMES |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-Embedding-8B, single step | 63.16 | 14.70 | 26.79 | 67.80 |
| Qwen3-Embedding-8B, same RDR(4,3) tree | 62.68 | 16.91 | 27.65 | 68.25 |
| RDR-8B single step | 58.51 | 16.87 | 28.63 | 66.77 |
| RDR-8B chain (4 states) | 80.72 | 23.13 | 37.70 | 74.09 |
| RDR-8B tree RDR(4,3) | 80.14 | 25.28 | 37.78 | 77.41 |

Cost on MuSiQue, one A100-80GB: single step 30 ms encode; chain 151 ms; RDR(4,3) 1,020 ms (~34× single step). Search
itself is < 1 ms at 11.7 k passages. With a 27 B LLM reranker over the top 50, RDR still leads (MuSiQue 86.7 vs 78.0).

Single-hop nDCG@10 average over five suites: Qwen3 55.79, RDR single 56.83, RDR(4,3) 59.34; but RDR trails its base
model on NanoBEIR and CoIR and the average gain is driven by conversational TopiOCQA (+11.4) and BRIGHT.

BrowseComp+ agent (README, not paper): RDR alone 85.2% vs Qwen3 alone 81.9%; **with BM25 added to both, 88.8% vs
88.2% (p = 0.63, a tie)**; BM25 alone 84.7%.

## 6. Critical assessment

1. **Model and recursion only work together.** The base model gains nothing from the same tree; the fine-tuned model is
   *worse* than its base at single-step retrieval on several suites. The headline jump is measured from RDR's weaker
   root (+21.6 R@5 MuSiQue); against the base model's single step it is +17.0, still large on multi-hop.
2. **Most of the gain is in a 4-pass chain.** Chain ≈ tree (mean 53.9 vs 55.2 R@5) at ~1/7 of the cost. Any pilot
   should start with the chain.
3. **Hybrid lexical retrieval narrows the gap.** No BM25 or hybrid baseline appears in the retrieval tables; in the one
   agent experiment with BM25 the RDR advantage vanished. Our pipeline is already hybrid with a reranker, and EPFO
   questions are rich in exact identifiers (para numbers, form numbers, circular numbers) where BM25 is strong.
4. **Benchmarks are English Wikipedia/web multi-hop.** Their hops are entity bridges ("the director of the film that…").
   EPFO multi-document needs are different: *the later circular that amends this one*, *the exception in another
   paragraph*, *the effective date stated elsewhere*. Whether the learned "next document" skill transfers is unknown.
5. **Not tested**: approximate indexes, corpora > 1 M, non-English data, quantisation, BM25 hybrids, seeds, data-mix
   ablations. RRW is not released, so the model cannot be retrained or adapted to Hindi with the same recipe.
6. **Instruction sensitivity**: the code notes that some root wordings "make the RDR-8B root collapse"; domain
   instructions would need care.

## 7. Feasibility for this project

| Concern | Assessment |
| --- | --- |
| Index | New 4096-d index: 131,176 × 4096 × 2 bytes ≈ **1.07 GB fp16** (vs 203 MB today). Fits on any of the candidate GPUs; too large for the Space's free storage/LFS budget alongside the current index |
| Encoding the corpus [estimate] | MuSiQue: 11.7 k passages in ~5 min on one A100 ⇒ ~2.3 k/min ⇒ **~55–60 min** for 131 k passages of similar length on an A100; similar or faster on H100; ~1.5× on L40S. On this CPU: days (impractical) |
| Query latency [estimate] | Chain ≈ 0.15 s and tree ≈ 1 s per query on A100 (paper, short corpus); our hybrid + reranker adds ~1 s on CPU today |
| Hindi | Blocking unknown; 7% of passages contain Devanagari and the Hindi question path matters |
| Temporal applicability | Only via `exclude=` of documents issued after `as_of` at every state; workable but not native |
| Deployment | Needs a GPU service; the current Hugging Face Space is CPU-only. A separate GPU endpoint is new infrastructure |

**Verdict.** RDR is the more promising of the two projects for this domain, and it is cheap to *evaluate* offline on a
rented GPU (one hour of encoding plus a few hundred queries). It is not yet justified for production: the English-only
fine-tune, the BM25 tie, and the absence of any evidence on administrative/legal text are open risks. Run the pilot in
BENCHMARK_PLAN.md with the chain search, fused with the existing BM25, before any integration.
