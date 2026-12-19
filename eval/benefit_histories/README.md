# Initial benefit-history retrieval cases

Run from the repository root.

```sh
python -m pytest -q tests/test_benefit_histories.py tests/test_verified_collections.py
```

The cases check automatic routing and a source physical page within the first five results. They use curated retrieval with an empty hybrid fallback and make no inference-provider call. They cover EDLI continuous service and account transfer, supplementary claims, EPS Table D, scheme certificates, e-nomination, industrial-accident claims and minor bank accounts.

These are initial development cases derived from the recovered sources. Generated answers, full entitlement conditions and legal completeness have not been evaluated. The 2024 numerical factors have automated bilingual and PDF row checks. Principal 2026 sources and recorded amendments are included, while historical originals, remaining amendments and case-specific transition applicability remain gaps. Independently reviewed questions are needed before making stronger accuracy claims.

The broader shared collection checks also verify subjects against source text, dates, scope exclusions and issue cutoffs. Original PDF digests are checked when local ignored originals exist. Missing public URLs and unknown commencement dates in the shared register remain unresolved.

The 2026 Table-IV check covers Hindi physical pages 33–38 and English pages 75–79
of its principal gazette. The November 2024 EDLI source retains mirror provenance,
and tests distinguish notification, publication and retrospective commencement.
