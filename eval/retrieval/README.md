# Retrieval benchmark

Run from the repository root with the LFS index and cached retrieval models available. Use a new output file for each code or index revision. Add `--resume` only to continue an interrupted run with the same inputs.

```sh
python -m eval.retrieval.run processed_pdf_data/run.jsonl
python -m eval.retrieval.score processed_pdf_data/run.jsonl --out processed_pdf_data/scores.json
```

The runner uses automatic routing, named circular lookup and hybrid retrieval with Hugging Face offline. It stops before answer generation. For separate runs use `--subset policy` and `--subset citations` with different output files and pass both paths to the scorer. The scorer rejects duplicates, missing IDs and changed prompts or dates.

## Development results

The baseline uses the router at `4b54fa0`. Both runs use the same index and final labels, including equivalent Hindi gazette pages and the corrected opening page of EPF Scheme 2026 paragraph 51. The optional comparison file was disabled. See [before](before.json) and [after](after.json) for counts by group.

| Metric | Before | After |
| --- | ---: | ---: |
| Expected document first | 194/247 | 221/247 |
| Expected document in first five | 214/247 | 236/247 |
| Expected physical page first | 166/238 | 199/238 |
| Expected physical page in first five | 193/238 | 223/238 |
| All requested pages in first five | 192/238 | 222/238 |
| Empty retrieval for out-of-range references | 0/6 | 6/6 |

A document matches a curated ID or full source URL, or the specific original filename for older manuals. A page must belong to that document and carry physical PDF provenance. The first matching expected source earns a hit. The all-pages metric requires every evidence item. Reciprocal rank uses the first matching document in five, with zero for a miss. Results count chunks, so repeated pages occupy multiple positions.

* 160 questions reuse existing policy evaluation prompts and their dated evidence. All ranked results stayed unchanged. Fifteen still miss the requested page in the first five.
* 56 English and 22 Hindi questions name a numbered provision in the Code or a 2026 scheme. These are heading-based development examples. The target is the opening page in either language where labelled. A Hindi query may retrieve English evidence.
* Nine legacy references score document identity only. The existing EPS 1995 index lacks reliable numbered headings for paragraphs 11 and 16. Both cases still miss.
* Six impossible numbers test a narrow refusal condition. They do not measure general uncertainty handling.

This is a development set used to tune retrieval. It cannot establish accuracy for unseen questions, answer quality, completeness of a provision or legal applicability.

## Direct statutory lookup and optional comparisons

Try `EPF Scheme 2026 paragraph 46` in automatic search. The router looks for the heading in the indexed edition, returning up to five excerpts. It skips direct lookup for explicit policy selections and amendment or history requests. A missing heading can fall back to regular search. Legacy text has no verified consolidation date. Historical use needs independent review.

For local comparisons, set `EPFO_CROSSWALK_FILE` to an absolute path to a private schema 1 crosswalk outside this repository before starting the API. Ask `Compare EPF Scheme 1952 paragraph 61 with its counterpart`. This feature is off by default. It requires a single one-to-one link marked `topic` and a matching newer PDF digest. Older manual identity is by filename only. Both excerpts must be available by the cutoff under the edition checks. The router returns indexed text with a warning about equivalence and applicability. Private notes stay out of the result. Do not commit or deploy the private file.


## EPS and policy follow-up

[Follow-up results](repaired.json) use the same 253 questions and index. The expected document is in the first five in 247/247 answerable cases and an expected physical page in 238/238 page-labelled cases. First-document accuracy is 232/247 and first-page accuracy is 208/238. All required pages appear in 237/238 cases. The remaining multi-page miss is joint_declaration/jd31. The six out-of-range cases return no evidence.

The EPS HTML anchor manifest restores numbers from the saved issuer page's table of contents and matches unique openings in the existing text. It records the source URL and file digest and can be regenerated with scripts/build_eps_anchors.py. All 43 numbered entries match. Paragraph 13 preserves its deletion notice. Citations remain document-level.

Routing now recognises PPO revision, average monthly pension pay and Aadhaar-validated groups. Generic SOP questions can receive possible topic matches alongside general search without assigning a curated policy. Repeated identical subjects prefer eligible recent cover pages. Supersession and commencement requests favour the source-checked evidence pages. These changes improve this development set. Independent paraphrases and answer review are still needed.
