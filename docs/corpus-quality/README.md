# Corpus quality: findings and recommendation

Work done on 28 December 2026. The search index, the OCR stores and the PDFs were not changed. After the reports, steps 1 and 3 of the roadmap were
done in the code.

## Main findings

1. Hindi scans were read with a setting that destroys dates: 64% of their dotted dates are impossible, such as `26.05.207`.
   The same Tesseract with the languages in the other order had none in a 24-page test.
2. 75,714 of 136,525 passages cannot cite a page. A script that already exists could give a page to most of them. No wrong
   page number was found among 219 that could be judged.
3. 1,925 of 11,673 distinct circular files are verified online. 358 dead links were repaired.
4. Docling is not a better general reader for this corpus.

## Reports

| Report | Content |
|---|---|
| [architecture.md](architecture.md) | how the corpus is stored now, and the proposed flow |
| [audit.md](audit.md) | audit of all documents, records and passages; duplicates |
| [extraction-pilot.md](extraction-pilot.md) | Docling against the present method; retrieval test |
| [official-urls.md](official-urls.md) | which circulars are online, how it was verified, by folder |
| [page-provenance.md](page-provenance.md) | whether answers can point to the exact page |
| [text-policy.md](text-policy.md) | cleaning and correction rules |
| [metadata-model.md](metadata-model.md), [metadata.schema.json](metadata.schema.json) | proposed document record |

## Recommendation on Docling: supplement, not replace

* **Not as a replacement.** On the 10 reference pages the project's own reread script was the most accurate overall (CER 0.139;
  Docling's best 0.218), took less than half the time, and lost no page. Docling silently lost 6 of 102 pages.
* **Possibly for tables.** With its default reader it was best at English dates and table rows. That rests on three
  table pages, so it needs its own trial first.
* **Not EasyOCR or RapidOCR for Hindi.** Both are far worse than Tesseract; EasyOCR also needs 85 seconds a page.

The larger gains need no new tool.

## Roadmap

| Order | Step | Why | Effort | Embedding again? |
|---|---|---|---|---|
| 1, **done** | Use `eng+hin` instead of `hin+eng` in `epfo/offline_index.py` (three places), `scripts/index_statutes.py` and `scripts/make_searchable_copy.py` | impossible dates fell from 28 of 44 to 0 of 48 | a few lines and a test | no |
| 2 | Run `scripts/backfill_pages.py` for the 75,714 passages without a page | about 86% could be matched in a sample | a few hours, mostly OCR | no |
| 3, **done** | Add the new verified links to `epfo/pdf_links.json` (358); allow a second host there | dead links repaired | an hour | no |
| 4 | Read the 5,137 Hindi pages again with the reread method; rebuild their 5,349 passages | Hindi questions 3/7 to 7/7 | about 5 h of OCR, then embedding | only those passages |
| 5 | A person checks `eval/extraction/reference.json`; add about 20 more pages, with more tables | makes the figures firm | half a day of a person's time | no |
| 6 | Read flagged English pages again (many unknown words, low confidence) | text flags in the audit | hours | only changed passages |
| 7 | Document store with `document_id`, readings and corrections | identity, conflicts, history | a few days | no |
| 8 | Docling trial on 50 table pages, compared with the present reading page by page | the one place it was better | a day | no |

Each step writes to a staging folder, reports the difference and can be undone by keeping the old index pin. Steps 1 to 3
are independent of each other.

Step 1 affects only pages read from now on. Ten Hindi Gazette pages were also compared before changing
`scripts/index_statutes.py`: the Hindi words were the same (4,509 and 4,507) and more numbers were read (178, not 152).
Pages already read keep their damaged dates until step 4.

## Cost of reading the whole corpus (71,842 pages)

| Method | Seconds a page | One process, this machine | Output |
|---|---|---|---|
| Present | 2.4 | about 2 days | 0.2 GB |
| Reread | 3.4 | about 2.8 days | 0.2 GB |
| Docling with Tesseract | 8.2 | about 6.8 days | 2.2 GB |
| EasyOCR | 85 | about 70 days | 1 GB |

Estimates: the time of 12 sample pages (27 for EasyOCR) multiplied by the page count. Two or three processes would shorten it, but
Docling needs up to 2 GB for each. All software is free and runs locally, so there is no fee. **A full run is not
recommended:** 31,183 pages have a text layer, and most of those are good.

## Not finished, or not known

* The reference texts are not yet checked by a person, so all accuracy figures are provisional.
* Answers written by the language model were not tested.
* For 9,745 of 11,673 distinct circular files no current official address is known. That is not evidence that they are offline.
* Page numbers of statute passages were not tested (no local copy in the mirror).

## Commands

Run from the repository root. `OFFLINE_INDEX_ROOT` in `.env` names the local copy of the old website.

```bash
export PYTHONUTF8=1; PY=.venv/Scripts/python.exe; A=processed_pdf_data/corpus_audit

# Audit (each part takes seconds to about a minute; hashes longer the first time)
for part in hashes documents pages records passages dates; do $PY -m scripts.audit_corpus $part --out-dir $A; done
TESSDATA_PREFIX=<folder> $PY -m scripts.audit_corpus language_order --out-dir $A
$PY -m scripts.classify_duplicates --audit-dir $A --out $A/duplicates.json
$PY -m scripts.check_page_labels --size 60 --out $A/page_labels.json

# Official addresses (resumable; every answer is cached)
R="$PY -m scripts.recover_official_urls"
$R inventory
$R harvest --listing-html <saved listing page>
$R evidence --file $A/saved_html_direct.jsonl
$R probe --names 300                       # the CDN
$R probe --names 300 --host site           # the site's own host
$R confirm --size 3000
TESSDATA_PREFIX=<folder> $R compare
$R report
$R links                                   # adds verified addresses to epfo/pdf_links.json

# Pilot. Docling lives in its own environment:
#   python -m venv <dir>/venv; <dir>/venv/Scripts/pip install docling==2.159.2 easyocr==1.7.2 psutil
$PY -m eval.extraction.sample --audit-dir $A --out eval/extraction/sample.json
$PY -m eval.extraction.run_existing --sample eval/extraction/sample.json --tessdata <folder> --out <dir>/out/existing.jsonl
$PY -m eval.extraction.run_existing --reread --sample eval/extraction/sample.json --tessdata <folder> --out <dir>/out/reread.jsonl
for s in default replace_broken tesseract_full tesseract_auto rapid_devanagari easyocr_en_hi; do
  TESSDATA_PREFIX=<folder> <dir>/venv/Scripts/python eval/extraction/run_docling.py --setup $s \
    --sample eval/extraction/sample.json --mirror <website folder> --out <dir>/out/$s.jsonl --json-dir <dir>/out/json-$s
done
$PY -m eval.extraction.score --runs <dir>/out --out eval/extraction/results.json
<dir>/venv/Scripts/python eval/extraction/chunk_docling.py --json-dir <dir>/out/json-tesseract_auto --out <dir>/chunks.jsonl
$PY -m eval.extraction.retrieval --runs <dir>/out --chunks <dir>/chunks.jsonl --out eval/extraction/retrieval.json
```

The Tesseract data folder must be complete (`eng`, `hin`, `osd`, `configs`, `tessconfigs`).
