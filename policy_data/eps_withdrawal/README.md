# Eps Withdrawal

6 document entries are included. Physical page provenance and PDF digests are retained. English sections of principal 2026 schemes are extracted with their original physical page numbers. Shared death-claim originals are referenced from nomination_death_claims.

The follow-up batch adds the 2025 EDLI gazette, principal 2026 scheme, August corrigenda and applicable EPS amendments. Checked relationships are limited to the actual correction or amendment scope. Each page of the corrigenda is retained as required relationship evidence. The source-stated lineage and savings appear in ../benefit_transitions.json.

Issue dates, publication dates and commencement remain distinct. In particular GSR 847(E) is dated 25 September, bears publication identification 29 September and states commencement on 17 September. Search cutoffs still filter issue dates, so this is not a retrospective applicability engine.

## Coverage limits

* Initial source inventory, not a complete entitlement or amendment history.
* Issue-date filtering does not establish retrospective applicability or commencement. No whole-document effective date has been inferred.
* Originals were recovered from the local public-website archive. Hashes identify those copies; live URL reproduction has not been verified in this batch.
* Physical page provenance is retained. OCR tables may lose columns or digits. Read the original before using any numeric factor. No benefit calculator is supplied.
* The scheme-certificate process is included, but the full EPS 1995 baseline, FPS 1971 transition, and all earlier and later instructions remain gaps.
* Principal 2026 gazettes, August corrigenda and recorded EPS amendments are included. Historical originals, all intervening amendments and case-specific savings remain incomplete.
* Commencement evidence is recorded only where the source states it. Retrospective amendments remain unavailable before their issue date under the current search cutoff.
* The 113 Table D factors agree in Hindi and English and with PDF row alignment. This does not determine eligibility, service rounding or applicability. The 2026 Table-IV also passed bilingual and row-alignment checks; equal factors do not establish equal entitlement conditions.

The 2024 Table D check is in eps_withdrawal/table_d_2024.json and scripts/verify_eps_table_d.py. All 113 factors agree in both languages and match native PDF row positions. This does not establish entitlement, service rounding or the correct table for a particular claim. The 2026 Table-IV also passed these checks for 113 factors, using Hindi physical pages 33–38 and English pages 75–79. Its factors agree with the 2024 table. Eligibility and transition conditions remain separate. No calculator is supplied.

Development cases are in eval/benefit_histories/cases.json. Originals remain ignored. Source statements and their visual checks do not certify complete legal applicability.

To reproduce the 2026 check with the local original, run

python -m scripts.verify_eps_table_d policy_data/eps_withdrawal/pdfs/eps-scheme-2026-06-29.pdf --edition 2026

The output is table_iv_2026.json. The closing bracket on the final gazette row is
retained in the source and normalised only when checking the numeric token.
