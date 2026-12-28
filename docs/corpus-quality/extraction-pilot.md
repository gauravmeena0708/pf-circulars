# Docling against the present reading of PDFs

**Conclusion: do not replace the present pipeline. Fix its Hindi setting and use its better OCR script first. Docling is worth
a second, small trial for table pages only.**

The accuracy figures are **provisional**: the reference texts were transcribed from page images by the AI assistant that ran
this pilot, not by a person. `verified_by` in `eval/extraction/reference.json` is still empty.

## What was compared

70 documents, 102 pages: 7 documents from each of 10 groups (old scans, poor scans, recent digital, Hindi or bilingual,
tables, annexures, long manuals, broken text layers, known OCR errors, no known official address). Chosen with seed 7;
the list is `eval/extraction/sample.json`. Staff lists, RTI papers and other personal papers were left out. Accuracy is
measured on 10 of these pages; the other 92 give speed and failure figures.

| Setup | What it is |
|---|---|
| Present | text layer, else Tesseract at 300 dpi (`hin+eng` for Hindi) |
| Present, reread | `scripts/reread_poor_scans.py`: `eng+hin`, rotation, background removal, always OCR |
| Docling default | Docling 2.159.2 with RapidOCR (Chinese and English model) |
| Docling, broken layer replaced | the same with `replace_broken_text_layer` |
| Docling, Tesseract, full page | `eng+hin`, 300 dpi |
| Docling, Tesseract, own choice | the same, Docling decides where to use OCR; broken layers replaced |
| RapidOCR Devanagari | 20 Hindi pages, 3 with a reference |
| EasyOCR English and Hindi | 27 pages, all 10 with a reference |

A local vision-language model was not tried: there is no GPU, and an earlier trial invented text. The GitHub README
loaded; the other three documentation pages did not, so options were read from the installed source code.

## Measured accuracy (10 pages)

| Setup | CER, all | English | Hindi | WER | Words found | Hindi words found | Dates | Amounts | Numbers | Table rows whole |
|---|---|---|---|---|---|---|---|---|---|---|
| Present | 0.230 | 0.290 | 0.109 | 0.296 | 79% | 57% | 6/26 | 4/57 | 3/7 | 0% |
| **Present, reread** | **0.139** | **0.163** | **0.091** | **0.196** | 91% | **91%** | 15/26 | 13/57 | **6/7** | 27% |
| Docling default | 0.453 | 0.288 | 0.781 | 0.505 | 67% | 0% | **20/26** | 53/57 | 4/7 | **38%** |
| Docling, broken layer replaced | 0.453 | 0.288 | 0.781 | 0.505 | 67% | 0% | **20/26** | 53/57 | 4/7 | **38%** |
| Docling, Tesseract, full page | 0.240 | 0.306 | 0.107 | 0.271 | **92%** | 90% | 15/26 | **57/57** | 4/7 | 27% |
| Docling, Tesseract, own choice | 0.218 | 0.277 | 0.100 | 0.244 | **92%** | 90% | 15/26 | **57/57** | 3/7 | 33% |
| EasyOCR English and Hindi | 0.536 | 0.465 | 0.679 | 0.597 | 46% | 32% | 3/26 | 1/57 | 1/7 | 7% |
| RapidOCR Devanagari (3 pages) | 0.550 | - | 0.550 | 0.606 | 40% | 34% | 3/9 | 1/6 | 1/2 | - |

Read these with care:

* **50 of the 57 amounts come from one sideways table.** Docling turns it; the present method does not. The amounts column
  therefore says little about other pages.
* 10 of the 26 dates come from one table with "31st", "11th" and so on. Tesseract reads "11th October" as "117 October"
  in every setup; RapidOCR reads all 10 correctly. If only the ordinal ending is forgiven, the reread finds 21 of 26.
* Statutory references: 5 or 6 of 6 in all setups except EasyOCR (2).
* Reading order was right for 95% to 98% of line pairs in every setup except EasyOCR and RapidOCR Devanagari (90%, 92%).

## Speed, memory, storage, failures

| Setup | Seconds a page | Peak memory | Output | Pages lost |
|---|---|---|---|---|
| Present | 2.4 | small | text only, about 3 KB a page | 0 of 102 |
| Present, reread | 3.4 | several hundred MB for each worker | text only | 0 of 102 |
| Docling default | 8.1 | 1.9 GB | 24 KB a page (JSON) | **6 of 102** |
| Docling, Tesseract | 8.2 | 1.6 GB | 31 KB a page (JSON) | **6 of 102** |
| EasyOCR | 85 | 5.4 GB | 14 KB a page | - |

The first four times come from a clean run of 12 pages with nothing else heavy running. EasyOCR and all memory figures
come from the main runs, when other jobs were active.

"Pages lost" are pages where Docling returned nothing, or only `<!-- image -->`, although the page is full of text: for example page
3 of `CSD1_PendingDPGCases_1671.pdf`, where the present method reads 2,615 characters. Docling reported **success** each time,
so any use of it needs a check against the present reading. No setup raised an error.

## Examples

**Better: the date of a Hindi circular** (`BKG_ServiceCharges_100_Hindi_Sl.95.pdf`)

| Page image | `2007/100 दिनांक: 26.05.2017` |
|---|---|
| Present | `2007/700 दिनांक: 26.05.207` |
| Present, reread | `2007/100 दिनांक: 26.05.2017` |
| Docling default | the date is right, all Hindi is lost |
| Docling, Tesseract | `दिनांक: 26.05.2017` |

**Better: a table of dates** (`Circular_Sparrow_26082025.pdf`)

| Page image | `10th October, 2025` / `11th October, 2025` |
|---|---|
| Present | `10' October, 2025 11* October, 2025` |
| Present, reread | `10' October, 2025 117 October, 2025` |
| Docling default | `10th October, 2025` / `11th October, 2025`, in the right cells |
| Docling, Tesseract | `10' October, 2025` / `117 October, 2025` |

**Partly better: a sideways table** (`UpdEsttMaster.pdf`, page 4). Docling reads all 50 figures, but gives the table with rows and
columns exchanged and some cells merged ("73.67 72.90"), so no row has its office beside its figures. The present
method loses nearly all of them; the reread keeps 3 of 20 offices with their total.

**Worse: a whole Hindi page lost** (`PEN_OrderSCDRC_14707_Hindi.pdf`). Present: 1,901 characters. Docling: 0.

**Worse: broken-layer replacement** (`HINDISHABDFORWARDING_03062026.pdf`, page 4). It noticed the broken Hindi font, the only page
of 102 it changed, but RapidOCR cannot read Hindi, so 2,765 broken characters became 376 meaningless ones. With Tesseract the
same page is read correctly, as the reread also does.

**No difference: a digital page** (`SOP_Joint_Declaration_Version2.pdf`, page 11). The present text layer is already nearly
perfect (CER 0.003); Docling's is slightly worse (0.052), but it keeps the table's rows.

## Structure and page numbers

Docling gave a box and the right page number for all 4,064 text and table items. It found 2.2 headings a page, but many are letterhead
lines ("Head Office") or a salutation, and "Sub:" lines were marked as headings on only one of the reference pages. Headings were
not scored against a reference.

## Retrieval

30 questions written for the pilot pages (numbers, dates, references, conditions, amendments, tables, Hindi). The pilot
pages compete with 20,000 random passages of the live index. Embeddings and ranking are fixed: multilingual E5 and BM25, joined by rank.
The reranker was left out of every run.

| Text | Page first | Page in first 5 | Circular in first 5 | MRR | nDCG@10 | Hindi | Tables |
|---|---|---|---|---|---|---|---|
| Present | 57% | 70% | 73% | 0.633 | 0.665 | 3/7 | 1/3 |
| **Present, reread** | **70%** | **80%** | **83%** | **0.745** | **0.781** | **7/7** | 0/3 |
| Docling default | 53% | 60% | 60% | 0.562 | 0.579 | 0/7 | 1/3 |
| Docling, Tesseract, full page | 67% | 80% | 80% | 0.729 | 0.755 | 6/7 | 1/3 |
| Docling, Tesseract, own choice | 67% | 80% | 80% | 0.733 | 0.765 | 6/7 | 1/3 |
| The same, passages follow the structure | 67% | 80% | 80% | 0.735 | 0.774 | 5/7 | **2/3** |

One question is 3.3 points, so the difference between 70% and 80% is three questions. The Hindi gain is clear; the differences between the
80% rows mean nothing. Passages that follow the structure (Docling's `HybridChunker`, 256 tokens) did no better
overall. Three questions about the APAR circulars failed in every setup, because many similar APAR circulars compete.

Whether a written answer cites correctly and keeps the legal meaning was **not** tested, because that spends the answer
model's daily allowance.

## Limits

* 10 reference pages, written by an AI assistant, with one table dominating the amounts. A person who reads Hindi and
  English should check them; then run `eval.extraction.score` again.
* The questions were written by the same assistant after seeing the texts.
* The reread always uses OCR, even where a good text layer exists. In use it should read only flagged pages.
* Docling must be given a complete Tesseract data folder, including `configs/tsv`; otherwise it fails on this machine.
