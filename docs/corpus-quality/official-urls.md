# Which circulars are still online, and at which address

Made with `scripts/recover_official_urls.py` on 28 December 2026. Data: [coverage](data/url_coverage.json),
[358 new verified links](data/new_verified_links.csv), [sample of matches](data/url_matches_sample.csv).

## Result

| Status | Distinct files | Files | Meaning |
|---|---|---|---|
| `VERIFIED_EXACT_HASH` | 1,925 (16%) | 2,175 | downloaded from an official host; SHA-256 equals the offline original |
| `VERIFIED_CONTENT_EQUIVALENT` | 1 | 1 | other bytes, same content (rules below) |
| `AMBIGUOUS` | 2 | 4 | a file of that name is online, with other content |
| `UNRESOLVED` | 9,745 (83%) | 11,666 | no match found. **This does not show that the file is offline** |

* 1,767 distinct files were verified on the CDN and 158 more only on the site's own host. Where a file is on both, the
  report prefers the published address, so its count by host differs slightly.
* 358 recorded links that are dead and had no repair now have a verified address: 198 on the CDN, 160 on the site's
  own host. They are in `epfo/pdf_links.json`. (`recorded_links_newly_verified` in the coverage file counts only the last
  round.) Of the 1,544 repairs that were already in `epfo/pdf_links.json`, 1,543 were confirmed; the other could not be checked,
  because the mirror has no copy in that folder.
* The 1,971 circular entries contain 1,956 distinct PDF URLs. Thirteen entries lack a valid PDF link.
  The navigation also links to the Citizen's Charter, bringing the page total to 1,957 working PDF URLs.
  On other public pages, 59 links returned 404 and two returned 403. The coverage file lists them under
  `listed_or_linked_addresses_not_served`.
* 806 different files on the CDN are not in the offline circulars folder. Many are not circulars.

## Two hosts, and a mistake that was corrected

Published links use two hosts, and they do not hold the same files:

| Host | A missing file gives | Fingerprint |
|---|---|---|
| `pmvbry-cdn.epfindia.gov.in` | 403, the same as a refusal, so it proves nothing | ETag = MD5 for files uploaded in one part |
| `pmvbry.epfindia.gov.in` (and `www.epfo.gov.in`) | 404, which does show that this name is not there | none; the file must be downloaded |

The first version of the script rewrote every link to the CDN. It therefore reported 114 listing links as refused. An
independent check of a saved copy of the listing showed that all 114 are served by `pmvbry.epfindia.gov.in` and match
offline files, 107 of them new (`saved_html_direct.jsonl`; 8 were downloaded again here and all agreed). Now a published
address is kept exactly as published, and the same path on another host is a separate candidate with its own answer.

## By offline folder

The folders cannot be matched one to one. The old site had year folders; the new one put nearly all old files into one
flat folder, `/wp-content/uploads/2025/09/`, and added `-1`, `-2` and so on to repeated names. The table therefore counts
the files of each offline folder that were found anywhere on the official hosts.

| Offline folder | Files | Verified online | Share |
|---|---|---|---|
| (top) | 5 | 1 | 20% |
| OldCirculars_Notifications | 219 | 0 | 0% |
| Y2009-2010 | 1,042 | 102 | 10% |
| Y2010-2011 | 1,044 | 102 | 10% |
| Y2011-2012 | 699 | 69 | 10% |
| Y2012-2013 | 734 | 78 | 11% |
| Y2013-2014 | 1,352 | 93 | 7% |
| Y2014-2015 | 1,118 | 97 | 9% |
| Y2015-2016 | 984 | 113 | 11% |
| Y2016-2017 | 876 | 156 | 18% |
| Y2017-2018 | 815 | 205 | 25% |
| Y2018-2019 | 733 | 112 | 15% |
| Y2019-2020 | 573 | 115 | 20% |
| Y2020-2021 | 320 | 100 | 31% |
| Y2021-2022 | 334 | 97 | 29% |
| Y2022-2023 | 495 | 101 | 20% |
| Y2023-2024 | 458 | 107 | 23% |
| Y2024-2025 | 402 | 89 | 22% |
| Y2025-2026 | 395 | 199 | 50% |
| Y2026-2027 | 176 | 75 | 43% |
| YOld Circulars | 1,072 | 103 | 10% |

## Method

1. **Inventory.** SHA-256 and MD5 of all 13,846 offline circular files; 11,673 are distinct.
2. **Harvest.** PDF links, as published, from the listing and the public pages named in the site's sitemap.
3. **Fingerprint (CDN only).** An ETag equal to the MD5 gives only the provisional status `FINGERPRINT_MATCH`.
4. **Names.** Asks for the name WordPress would have given each file, on either host.
5. **Evidence.** Takes over downloads checked elsewhere, if they record address, status and SHA-256.
6. **Compare.** Same name but other bytes: `scripts/pdf_equivalence.py` compares the content.
7. **Confirm.** Downloads the file and checks the SHA-256. A failed check overrides a fingerprint or an equal size. This
   happened once: `RR_DEOGradeB.pdf` has the size of an offline file but other content, and is not counted.

Two files count as equivalent only if the page counts agree, all dates, numbers, statutory words, negations and
"shall/may/must" are the same in the same order, 98% of the words agree, and no small area of the page pictures differs.
The first version compared pictures only and accepted circulars with different effective years. Files that merely look
alike stay `HIGH_CONFIDENCE_CANDIDATE`, which is unverified.

Weaker clues (number and date, title and date, file name) can only suggest a candidate. They were not enough alone: in a
sample of 40 listing entries matched by title, 22 were ambiguous, for example several RTI replies with one title.

Not used, because they are not open: the WordPress media list (needs a login) and folder listings (refused).

## How many more could be found by name?

One random sample of 300 distinct files was tried on both hosts; 41 were already matched.

| Host | Rounds of names | Found among the other 259 | Estimate for all unresolved files |
|---|---|---|---|
| CDN | 7 | 0 | at most about 110 (95%) |
| Site's own host | 4 | 2, both in the first round | about 75, likely between 10 and 270 |

* **CDN: not worth continuing.** The wider search was stopped after about 5,000 requests without a find.
* **Site's own host: the first round was then run** for all 9,797 files still unmatched. About 13,400 requests found 49 more
  files, within the estimated range. The later rounds found nothing in the sample and were not run for all files.

Unresolved files have now been asked for under their first likely names on the site's own host. Most have not been asked for
on the CDN; the note in the coverage list gives the answers.

The brief's names map as follows: `BROKEN_URL` is the 59 addresses with 404, and the 2 with 403 are inaccessible;
`NOT_FOUND` is not used, as absence cannot be shown; `NOT_CHECKED` is `UNRESOLVED` with the note "no name asked yet".

## Next steps

1. **Done:** the 358 links are in `epfo/pdf_links.json`. An entry on the site's own host is
   a full address; `epfo/official_links.py`, `archive/pdf-links.js` and `scripts/sync_offline_pdfs.py` accept both forms.
2. Let `scripts/resolve_pdf_links.py` accept a match by SHA-256 instead of size, and look on both hosts.
3. For unresolved files, keep the retired address, labelled as such, and the Internet Archive link. In a sample of 25, 3
   were archived with the same bytes, 17 were not archived and 5 did not answer.
4. Ask the website team for a list of the media folder. That would settle the unresolved files at once.
