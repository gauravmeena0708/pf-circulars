# Can an answer point to the exact page?

Checked with `scripts/check_page_labels.py` (60 passages from each origin, seed 7; results in
`processed_pdf_data/corpus_audit/page_labels.json`).

## Where page numbers exist

| Origin of the passages | Passages | With a PDF page number |
|---|---|---|
| First import | 75,714 without, 941 with | 1% |
| Curated policy evidence | 7,841 | 100% |
| Missing pages, added later | 40,829 | 100% |
| Statutes, old notifications, staff rules, Hindi circulars | 11,200 | 100% |
| **All** | 136,525 | **45%** |

The application shows a page only for `physical_pdf_page`, so the others are cited without a page, not with a wrong one.

## Are the page numbers right?

Of 360 labelled passages sampled, 78 had no local copy to compare with, including all 60 statute passages. For the
other 282:

* 216 fit their page and no other page fitted better. 130 of these were checked against the PDF's own text layer, which
  is independent of the index.
* 62 could not be judged, because the text layer or the stored text of the page is too poor, and 1 passage was too short.
* 3 seemed wrong. Looking at the page images showed all three labels to be right; the stored readings were at fault.

**No wrong page number was found.** With 219 judged, the share of wrong labels is probably below about 1.4%. The statutes
were not tested.

## Can the missing page numbers be recovered?

Yes, mostly. Of 60 unlabelled passages, 50 had a local copy, and for 43 of those (86%) exactly one page fits under the rules
of `scripts/backfill_pages.py`. That suggests roughly 50,000 to 60,000 passages could get a page. Only metadata changes, so
no text is embedded again. This is the cheapest large improvement found in this work.

## What a passage can be traced to

| Item | Today | With the proposed record |
|---|---|---|
| Stable document ID | no; retired URL or file name | `document_id` |
| Original PDF | by URL or name; SHA-256 only for curated sources and statutes | SHA-256 |
| Official address and its status | address yes, status no | `sources` |
| PDF page | 45% of passages | most, after the back-fill |
| Printed page | no | optional |
| Section heading | numbered provisions of some statutes only | from a layout reader, where one is used |
| Text span, box on the page | no | Docling gives a box for each item: 4,064 of 4,064 items in the pilot had one, all on the right page |
| Extraction version, corrections | method only | `readings`, `corrections` |

## End to end

On the 238 page-labelled questions of `eval/retrieval`, the expected page is among the first five results in 238 and first
in 208 (existing result, `eval/retrieval/repaired.json`; those questions were also used to tune retrieval, so expect less on
new ones). On the 30 new pilot questions over ordinary circulars, the right page was in the first five in 21 with the
present text ([extraction-pilot.md](extraction-pilot.md)). The gap comes from circulars outside the curated histories.

Not tested: whether the written answer cites the right source. That needs the answer model, which shares its daily
allowance with the live service.
