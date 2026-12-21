# Hardware requirements

**M** = measured on this machine on 21 December 2026. **P** = published by the RDR/LGR authors. **E** = our estimate,
with the reasoning given. Prices are rough 2026 on-demand cloud ranges (assumptions; check a provider before budgeting).

## 1. Local environment (M)

| Item | Value |
| --- | --- |
| CPU | Intel Core i5-10400, 6 cores / 12 threads, 2.9 GHz |
| RAM | 15.8 GB |
| GPU | Intel UHD 630 only; **no CUDA GPU**, no `nvidia-smi` |
| Disk | 454 GB, 192 GB free |
| Python | 3.14.7 (Anaconda) in `.venv` (RDR supports 3.10–3.13; a separate venv would be needed) |
| PyTorch | 2.14.1+cpu, `cuda.is_available() == False` |
| FAISS | 12 OpenMP threads |
| Local inference | Ollama with `GLM-OCR` (1.4 GB) and `gemma-4-E4B` Q4 (6 GB) |
| Production | Hugging Face Docker Space, CPU, one uvicorn worker; answers through Groq (`gpt-oss-20b`) |

### Current pipeline cost (M)

| Step | Value |
| --- | --- |
| Cold load: E5 small / cross-encoder / index + passage store | 26.8 s / 4.7 s / 9.5 s |
| First BM25 load | ~7 s |
| Query embedding | ~29 ms |
| Exact search, 131,176 × 384 fp32 | ~18 ms |
| Cross-encoder over 20 candidates | 1.0–1.5 s (CPU) |
| Hybrid retrieval end to end, warm | 0.26–1.84 s |
| Resident memory | 2.66 GB |
| Passage embedding (E5 small, CPU) | ~12 passages/s ⇒ ~3 h for the corpus |

## 2. RDR-8B on this corpus

Corpus: 131,176 passages, median 476 characters (≈ 120–150 tokens for English; E). Devanagari and OCR noise can
inflate token counts 2–4× for the 7% of Hindi passages and for noisy scans, so the encoding times below are lower
bounds; measure tokens per passage before renting.

| Quantity | Estimate | Basis |
| --- | --- | --- |
| Weights | 16 GB bf16 (P) | model card |
| GPU memory for serving | 20–30 GB for 512-token passages and 4-document states (E) | weights + activations; REPRODUCE.md's 80 GB is for 8,192-token single-hop documents |
| Index | 131,176 × 4,096 × 2 B = **1.07 GB fp16** (E, arithmetic) | vs 0.20 GB today |
| Corpus encoding | A100: ~55–60 min; H100: ~30–40 min; L40S: ~80–100 min (E) | P: MuSiQue 11,656 passages in ~5 min on one A100; our passages are similar or shorter; H100/L40S scaled by typical bf16 throughput ratios |
| Exact search per state | < 2 ms on GPU (E) | P: 0.59 ms at 11.7 k for 40 states; scales linearly |
| Query latency, chain (4 states) | ~0.15 s on A100 (P, MuSiQue) | encoder dominated |
| Query latency, tree RDR(4,3) | ~1.0 s on A100 (P) | ~23–40 encodings |
| Concurrency | ~6 chain queries/s or ~1 tree query/s per A100 without batching (E); batching across queries raises this several-fold (P: level-synchronous batches) | |
| On this CPU | Not feasible: 16 GB of weights in 15.8 GB of RAM; encoding would take days (E) | |

## 3. LatentGraphRAG on this corpus (E)

| Quantity | Estimate |
| --- | --- |
| Extraction calls | ~4 per passage ⇒ ~525,000 LLM calls |
| Extraction tokens | 1–2 billion input tokens (few-shot prompt + passage per call) plus output |
| Extraction time | Several days on one H100 with a ~27–30 B model under vLLM; roughly 2–3× longer on L40S |
| Memory units | 5–20 per passage ⇒ 0.7–2.6 M units |
| Memory index | 5–21 GB fp16 at 4,096 d |
| Query | Two RDR trees ⇒ ~2 s on A100 |
| Re-extraction | Needed whenever prompts or the extraction model change; incremental update is not supported by the code |

## 4. Candidate GPUs

| GPU | Fits RDR-8B serving? | Corpus encode | Notes |
| --- | --- | --- | --- |
| L40S 48 GB | Yes, comfortably for 512-token passages | ~1.5 h | Cheapest option (~US$1–2/h, assumption); no NVLink; ample for a pilot |
| A100 40 GB | Yes, with modest batches | ~1 h | Tight if an extraction LLM shares the card |
| A100 80 GB | Yes | ~1 h | The authors' reference card |
| H100 80 GB | Yes | ~0.5 h | Only needed for LatentGraphRAG extraction or high concurrency |

## 5. Cost of a pilot (E)

| Step | GPU hours (L40S) |
| --- | --- |
| Encode full corpus with RDR-8B | ~1.5 |
| Encode with base Qwen3-Embedding-8B (arm B) | ~1.5 |
| 500 benchmark questions × arms C–F | < 0.5 |
| Setup, downloads (~32 GB of weights), retries | ~2 |
| **Total** | **≈ 5–6 GPU hours ≈ US$10–15 on a rented L40S (assumption)** |

A smaller pilot is possible: encode only the passages of documents that appear in the benchmark plus their BM25 and
E5 neighbours (≈ 20–30 k passages) in ~20 minutes, at the price of an easier corpus. Use it only as a smoke test.

Nothing in this study needs an H100. LatentGraphRAG extraction is the only step that would, and it is not
recommended (see LATENTGRAPHRAG_ANALYSIS.md).

## 6. Production implications (E)

Adopting RDR in production would mean a GPU inference endpoint beside the CPU Space (a new service, contrary to the
"no new infrastructure" preference), an index ~5× larger than today's that cannot ride in the Space image, and a second
embedding pipeline for new circulars. Running it only as an optional "deep search" mode reduces load but not the
infrastructure. Before that, a CPU-only alternative should be measured: reference-following over cited circular
numbers (INTEGRATION_PROPOSAL.md, arm K), which needs no new model.
