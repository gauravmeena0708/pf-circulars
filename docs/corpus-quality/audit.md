# Corpus audit

Made with `scripts/audit_corpus.py`, which only reads. Machine-readable results go to `processed_pdf_data/corpus_audit/`
(not committed). **Measured** means counted from the files; **heuristic** means a rule of thumb that can be wrong.

## Main findings

1. **Hindi scans lose their dates.** Tesseract was run as `hin+eng`. In those pages 4,613 of 7,189 dotted dates (64%) are
   impossible, such as `26.05.207`; for English OCR it is 3.4% and for text layers 3.0%. In the live index, 871 of 4,029
   dates (22%) in the added Hindi circulars are impossible. Reading 24 of those pages again as `eng+hin` gave 0 of 48
   impossible dates instead of 28 of 44, with no loss of Hindi words (6,663 against 6,600).
2. **More than half of the index has no page number.** 75,714 of 136,525 passages cannot cite a page. See
   [page-provenance.md](page-provenance.md): most can be repaired with a script that already exists.
3. **Most recorded official links are dead.** 9,209 of 10,854 recorded links point to the retired site and have no recorded
   current address; 358 dead links, including those of the curated histories, have since been repaired. See [official-urls.md](official-urls.md).
4. **Many files are copies.** 3,403 files belong to 1,171 groups of identical files, and 1,119 of the groups span several folders: the old site kept
   one circular under several years.

## Documents (measured)

| Check | Result |
|---|---|
| PDF files, distinct by SHA-256 | 14,526, 12,294 |
| Circular files, distinct | 13,846, 11,673 |
| Pages in the offline index | 71,842 |
| Not a PDF despite its name | 1 (`Y2017-2018/Conf_CBT_217_34960.pdf`) |
| No text at all | 101 documents |
| Fewer page texts than pages | 135 documents, 6,760 pages |
| Circular files without an issuer record | 1,122 |
| Date missing, number missing or without a digit, division missing | 49, 54, 22 |
| Mean OCR confidence below 60 | 657 documents |
| Issuer numbers shared by several records | 122 |

Heuristic: the listing's date was found on page 1 of 3,784 of 12,672 documents, and the number without its handwritten
serial on 5,005 of 12,668. A miss usually means poor OCR or a handwritten date. It does **not** show a wrong record.

## Page texts (heuristic flags)

| Reading | Pages | Many unknown words | Broken font characters | Digits mixed into words | Under 80 characters |
|---|---|---|---|---|---|
| Text layer | 31,183 | 1,116 | 776 | 481 | 17 |
| OCR, English | 28,762 | 1,438 | 0 | 647 | 225 |
| OCR, Hindi and English | 5,137 | 109 | 0 | 848 | 16 |

Also 250 text-layer pages with control characters, 301 with invisible characters, 575 documents with repeated headers or
footers and 157 with repeated paragraphs.

## Records and index (measured)

| Check | Result |
|---|---|
| Records in `circular-data.json` | 9,559; 64 without date, 54 without number, 55 without link |
| Index passages, vectors | 136,525, 136,525; ids aligned |
| Passages without date, without number | 2,237, 2,467 |
| Very short passages | 4,027 |
| Repeated passage texts | 1,926 |
| Circular sources not in `circular-data.json` | 230 |
| Recorded links with no passage | 1,460 (many are Hindi versions, or not PDFs) |
| Sources whose date is written in two formats | 589; no real conflict found |
| Sources with truly different numbers | 2 |

## Duplicates

`scripts/classify_duplicates.py` sorts them. Nothing is merged or deleted.

| Kind | Found | What to do |
|---|---|---|
| Byte-identical | 1,171 groups, 3,403 files | one document, all paths kept as aliases |
| Same text, other bytes | 22 pairs | one document after a person's look |
| Same number and date, texts differ | 10 pairs | another scan, corrected copy or translation: a person decides |
| Nearly the same words, but dates, numbers or operative words differ | 103 pairs | **separate documents** |
| Alike in part | 50 pairs | separate documents |

The fourth row shows why similarity alone is unsafe: it holds yearly repeats (`Calendar_budgetsessions_23012024` and
`Circular_PQ_10072024`), "old" and new versions, and some pairs that differ only by OCR noise. The words cannot tell
these apart, so none are treated as copies. Whether one circular replaces another is decided only from its own words, in
the curated histories. Different scans of one circular with very different OCR can be missed: only pairs at least 80%
alike were compared.

## Limits

* Text flags find suspicious pages; they do not prove errors. Accuracy was measured only on the pilot's reference pages.
* Links were checked against the official hosts only as far as [official-urls.md](official-urls.md) describes.
* 7,170 pages still wait for OCR in the offline index. Nearly all are in old editions and manuals: only one circular page is missing.
