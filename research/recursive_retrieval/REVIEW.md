# Independent review

After the first draft, the study was reviewed by a second agent (Google Antigravity CLI, `agy`, plan mode, read-only:
it was given the reports and could view, not run, files under `epfo/`, `web_api/` and `eval/retrieval/`). Each point
was checked against the code before it was accepted.

| Point raised | Checked | Disposition |
| --- | --- | --- |
| `as_of` defaults to today (`web_api/app.py:64`), so issue-date filtering removes nothing for most live questions; "single largest lever / costs nothing" overstated | Confirmed | Executive summary rewritten: matters for historical questions; supersession and effective dates are the real gap |
| `currency.build_currency` compares against `date.today()` and ignores `as_of` | Confirmed (`epfo/currency.py:72`) | Added to the plan (as-of-aware currency check) |
| Policy-lead filter keeps undated chunks (`policy_router.py:166`); provisions and named lookups do apply the cutoff | Confirmed | Wording made precise |
| `named_circulars.names_number` / `named_dates` cannot extract citations | Confirmed (`named_circulars.py:97–100`) | `ref_hop` now specifies a new citation parser |
| Proposed interface dropped the `extra` candidates used by currency; `score` mixes cosine, RRF and logits | Confirmed | Interface notes added |
| Existing retrieval set already has statute, Hindi, legacy and unsupported subsets and an all-pages metric | Confirmed | Summary corrected |
| Post-filtering some arms but excluding inside RDR biases recall | Agreed | All arms filter before their top-k cut |
| Cross-encoder rerank of hop results can demote short amending letters | Agreed | Hop results ranked by their own rule as well |
| Curated supersession demotion in arm J leaks ground truth | Agreed | J scored only on held-out relationships |
| Arms confounded (B hybrid vs C–E dense-only) | Agreed | Added B0 (dense-only Qwen3-8B) |
| Missed cheaper alternatives: BGE-M3, stronger multilingual reranker, parent expansion, field-boosted BM25, query decomposition | Agreed | Arms M, N, O added; decomposition left for later (needs an LLM per query) |
| Selection bias toward curated topics; first 60 items too few | Agreed | Mined vs drafted items reported separately; 60 items only gate GPU rental |
| Token inflation for Devanagari/OCR makes GPU time estimates optimistic | Agreed | Noted as lower bounds |
| Paper numbers come from a summarising fetch and a site transcription | Already stated | Kept the labels |
| `ref_hop` cost understated (OCR loss, self-references, hub fan-out) | Agreed | Fan-out cap, self-reference filter and an oracle measurement added |
