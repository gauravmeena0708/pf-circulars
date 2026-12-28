# How the corpus is stored and processed today

Everything here was read from the repository, the index files and the local mirror on 28 December 2026.

## Where things are

| What | Where | Notes |
|---|---|---|
| Original PDFs | local mirror of the old website (`OFFLINE_INDEX_ROOT`) | 14,526 files, 13.05 GB; not in the repository |
| Circular records | `circular-data.json` | 9,559 records: title, number, date, division, English and Hindi link |
| Page texts of the whole mirror | `_offline_index/circulars.sqlite` in the mirror | SQLite FTS5, one row for each page with the reading method and OCR confidence |
| Second readings of poor scans | `_offline_index/reread/poor_scans.sqlite` | 3,000 pages, English and Hindi |
| First import's texts | `ocr_updates/index-*.json` and older OCR JSON | many lost their page boundaries |
| Curated histories | `policy_data/<name>/` | page texts, SHA-256, checked relationships |
| Search index | `vector_store/data_index/` (Git LFS) | FAISS (211 MB), passages (260 MB), BM25 (25 MB); 136,525 passages from 9,767 sources |
| Link repairs | `epfo/pdf_links.json` | 1,544 retired addresses mapped to the CDN, matched by size |

## How a circular gets into the index

1. `scripts/fetch.py` reads the listing and adds new records.
2. `scripts/index_new_circulars.py` downloads and reads the PDF: text layer, else Tesseract.
3. `scripts/import_pf_circular_index.py` cuts pages into passages of 500 characters (50 overlap) and embeds them with
   multilingual E5 small.
4. Separate scripts added missing pages, statutes, old notifications, staff rules and Hindi circulars.
5. `deploy/runtime-assets.json` pins the three index files; the Docker build downloads them.

## What identifies a document

There is no stable document ID. A circular is known by its retired URL in the index, by its file path in the mirror, by
its list position and title in `circular-data.json`, and by a slug in the curated histories. File names are not unique
(the new site reuses `161.pdf` in several folders). SHA-256 is recorded only for the curated histories and statutes.
This is the main structural gap; [metadata-model.md](metadata-model.md) proposes a fix that keeps the present keys.

## Parts that were reused

`epfo/offline_index.py` (page texts), `scripts/reread_poor_scans.py` (better OCR), `scripts/backfill_pages.py` (page
numbers), `scripts/resolve_pdf_links.py` (names on the CDN) and `eval/retrieval/` (253 questions). No new runtime
dependency was added. Docling runs in its own environment outside the repository.

## Proposed flow

```
PDFs and listings -> identity (SHA-256) -> quality flags -> read again only flagged pages -> mechanical cleaning
  -> metadata checks -> document store -> passages with page and section -> search index
```

* **One SQLite document store** beside the offline index holds documents, sources, readings and corrections. 14,000
  documents and 72,000 pages need no Spark, Kubernetes or separate database server.
* **Fingerprint for each reading:** SHA-256 of the PDF, page, engine and version, languages, dpi. The same fingerprint is
  never read twice; a changed setting makes a new reading beside the old one.
* **Every step can be stopped, resumed and run dry**, as the existing scripts already do, and writes to a staging folder.
* **Rollback** is the index's present method: a new commit of the three files, then a new pin. The old pin restores the
  old index.

## Machine used

Intel i5-10400 (6 cores), 16 GB RAM, no GPU, Windows 11. Main environment: Python in `.venv`. Docling: a separate
environment under `%LOCALAPPDATA%\docling-pilot`.
