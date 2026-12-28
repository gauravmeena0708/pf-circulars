# Document record: proposed metadata model

The schema is [metadata.schema.json](metadata.schema.json). It is a proposal; nothing in the application uses it yet.

## Why the present fields are not enough

`circular-data.json` and the passage metadata hold title, number, date, division and links. They cannot say where a value
came from, that two sources disagree, that a link was checked, or that two paths are one file.

## Decisions

* **Identity is the bytes.** `document_id` comes from the SHA-256. Titles, numbers and file names all repeat: 122 numbers
  are shared by several records. The ID does not change when a better value for the number or date is found.
* **Every value states its basis:** `extracted`, `normalised`, `inferred` or `manually_verified`, with its source.
* **Conflicts are kept.** If the listing and page 1 give different dates, one is shown and the other goes to `conflicts`.
* **Links carry a status and a time.** Only a downloaded file with the same SHA-256 is `VERIFIED_EXACT_HASH`.
* **Copies are aliases.** All paths of identical bytes sit in one record. Similar documents are linked in `relations`.
* **`supersedes` needs evidence from the circular itself**, the rule the curated histories already follow.

## Fit with what exists

| Today | In the record |
|---|---|
| retired URL (key in the index, `pdf_links.json`, `policy_data`) | `legacy_ids`, and a `sources` entry |
| `title`, `circular_no`, `date`, `division` | `subject`, `circular_no`, `issue_date`, `division`, basis `extracted`, source `listing` |
| `page_number`, `page_provenance`, `extraction_method` | `readings` |
| curated relationship types and `source_checked` | `relations`, same names |
| offline index path and id | `files`, `legacy_ids` |

The search index would only gain `document_id` in the passage metadata. That changes `passages.db` but no text or vector,
so nothing has to be embedded again.

## Example

```json
{"document_id": "doc-0123456789abcdef", "sha256": "0123456789abcdef...", "page_count": 1,
 "circular_no": {"value": "बैंकिग/सेवा प्रभार/2007/100", "basis": "extracted", "source": "page image", "page": 1,
   "conflicts": [{"value": "2007/700", "source": "Tesseract hin+eng", "page": 1}]},
 "issue_date": {"value": "2017-05-26", "basis": "normalised", "source": "listing", "page": null},
 "files": [{"path": "Circulars/Y2017-2018/BKG_ServiceCharges_100_Hindi_Sl.95.pdf"}],
 "review_status": "needs_review"}
```

(The identifiers in the example are made up; the two number readings are real.)
