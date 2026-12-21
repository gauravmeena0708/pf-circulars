# Proposed policy expansion

Reviewed on 19 December 2026 against the current registry, employee-benefits sources, circular catalogue and public issuer search results.

The repository has 31 registered collections. Employee benefits already provides five matters covering devices, communications, newspaper, briefcase and medical. Its 24 documents include six with original physical-page text. Hardware specifications and staff transfer policy are separate collections. New collections should have distinct evidence histories and explicit exclusions.

## Status on 21 December 2026

Done (initial histories, gaps listed in each README): EDLI benefits, EPS withdrawal / Form 10C,
nomination and death claims, inoperative accounts, the SOP collections, and staff medical
benefits (Medical, FMA and Health check-up matters in employee benefits), LTC (`ltc`, 30 circulars)
and official tour TA/DA and air travel (`tour_travel`, 19 circulars).

Not started: the other employee-benefit matters (newspaper, telephone, laptop, briefcase older
originals), transfer and retirement travel, leased accommodation, children
education, further staff allowances, and the second list below.

## Proposed scopes

| Proposed group | Scope | Current position |
| --- | --- | --- |
| EDLI death and assurance benefits | Claim eligibility, nomination, eligible recipients, calculation, service continuity, claim documents and processing | New collection. Exclude EDLI exemption, budgets and investment |
| EPS withdrawal benefit and scheme certificate | Form 10C, contributory service, Table D, withdrawal versus scheme certificate, service history, EPS 1971 transition where relevant | New collection. Keep monthly pension, CPPS and contribution correction histories separate |
| LTC | Home town and all-India blocks, carry forward, eligible family, booking, special travel relaxations, advances, settlement and associated leave encashment | Done: `ltc` (30 circulars) |
| Official tour and training expenses | Travel entitlement, daily allowance, hotel, food, local travel, evidence and submission deadlines | Done: `tour_travel` (19 circulars). Excludes transport allowance, transfer TA and trustee travel |
| Transfer and retirement journey expenses | Transfer TA, composite transfer grant, family travel, baggage, joining time and retirement relocation | New collection or distinct matter within travel. Staff posting orders alone do not establish entitlement |
| Leased residential accommodation | Eligibility, city and cadre ceilings, hiring, rent revisions, deposits and relevant HRA interaction | New collection. Exclude office building leases and procurement |
| Newspaper | Residence newspaper reimbursement, eligibility, certification and claim period | Existing employee-benefits matter. Strengthen source history |
| Telephone, mobile and connectivity | Recurring bills, internet, eligible categories, certification and ceilings | Existing matter. Separate device purchase from recurring service charges |
| Laptop and personal devices | Eligibility, purchase/reimbursement, retention, replacement, repair, buyback and handover where documented | Existing matter. Keep procurement specifications in hardware norms |
| Briefcase and official bag | Eligible cadres, replacement cycle, purchase ceiling and documents | Existing matter with checked 2024 orders |
| Medical and pensioner health benefits | CGHS, CS(MA), reimbursement, FMA, dependants, referral and sanction powers | Done 21 Dec 2026 as Medical, FMA and Health check-up matters in employee benefits (38 checked originals); gaps listed in its README |
| Children education and hostel subsidy | Eligibility, certificates, academic period, disability provisions and revisions | New collection |

Further candidates include leave and leave encashment, transport allowance, dress/uniform allowance, overtime, honorarium, disability-related allowances, staff advances and staff retirement benefits. Assess each for enough original source material before registration.

Each named benefit can appear as a matter within a family. The current matter selector already supports this. A separate top-level history is useful when its amendment chain and source coverage justify it. Retain existing employee-benefits IDs while improving the subgroups to avoid duplicate routing and evidence.

## Catalogue leads

The companion policy-expansion-candidates.json records full titles, dates, links and the search patterns used. Counts are unique link matches within each bucket, overlap across buckets and include irrelevant titles.

| Search bucket | Title matches |
| --- | ---: |
| EDLI | 78 |
| EPS withdrawal, 10C or scheme certificate | 10 |
| LTC | 34 |
| Lease | 18 |
| Tour / TA / DA | 10 |
| Transfer expenses | 2 |
| Newspaper | 2 |
| Communications | 10 |
| Devices | 7 |
| Medical | 15 |
| Children education | 5 |
| Briefcase and other allowances | 21 |

For example, the newspaper bucket includes a webinar/public-announcement circular. Telephone buckets include directories. Device buckets include office specifications. These counts measure discovery leads and cannot be used as verified coverage totals.

Useful dates in the catalogue include the 24 June 2024 Table D circular, 17 December 2025 EDLI claims circular, 30 October 2025 LTC extension, 24 April 2025 lease revision and 1 February 2022 CTG-on-retirement circular. Dates remain catalogue metadata until confirmed from originals. The public web tool could not open the 2025 lease and LTC PDF links during this review.

## Evidence to recover

For member benefits collect the relevant old scheme, amendments, operational circulars, forms and newer 2026 scheme/transition instructions. Separately track publication, commencement, settlement-date rules and transition exceptions. Board approvals and publicity alone cannot establish the operative text.

For staff benefits collect the EPFO covering/adoption circular, enclosed DoPT/DoE/MoHFW instruction, amendments, applicable EPFO service regulations and sanction/delegation orders. Recover the complete tables and conditions. An enclosed government OM date is distinct from the EPFO adoption date. Rates depend on period, cadre, city and the actual order. Broad allowance revisions may affect several histories and should share evidence.

Public leads confirmed by search include the EPFO newspaper reimbursement circular, TA implementation orders, the 2022 leased-accommodation order and the July 2024 circular concerning allowance enhancement. These support building the groups. They do not certify present entitlements.

* [Newspaper reimbursement order](https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2018-2019/HRD_NewsP_Reimbursement_35.pdf)
* [TA implementation clarification](https://epfindia.gov.in/site_docs/PDFs/Circulars/Y2017-2018/HRD_RulesTA_7CPC_28.pdf)
* [Leased accommodation order](https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2022-2023/HRM-8-LEASEACCOMMODATIONVOL-IV-14937.pdf)
* [Allowance enhancement circular](https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2024-2025/Circular_HRD_04072024.pdf)

## Suggested build order

1. EDLI assurance benefit and EPS withdrawal/scheme certificate histories.
2. Recover and complete the five existing employee-benefits matters.
3. LTC, tour expenses and transfer/retirement expenses.
4. Residential lease and education/hostel subsidy.
5. Additional staff allowances after source inventory.

For every enabled group add date-boundary, scope-isolation and page-retrieval checks. Include Hindi and English questions, missing evidence and questions that confuse member benefits with staff benefits. Register specific groups ahead of broad overlapping routes. Verify source-stated relationships before marking them source_checked. No new routes or entitlement claims were enabled in this review.


## Additional expansion priorities

The wider review recommends these scopes alongside the initial list.

| Priority | Scope | Existing overlap |
| --- | --- | --- |
| First | Nomination, family definition, legal heirs and death-claim procedure | Shared evidence for EPF settlement, EPS survivor pension and EDLI |
| First | Inoperative and transaction-less accounts | Claim-authority collection covers delegation, not the entire procedure |
| First | EPF final settlement and payment failures | Claim forms/payments cover only part of the lifecycle |
| First | EPS monthly, early, disability and survivor pensions | Extend pension_member_rules with explicit matters and page coverage |
| First | Employer coverage, membership and wage components | ECR is operational reporting, with international-worker questions already separate |
| Next | Recovery, attachment, insolvency and prosecution | Damages/7A covers assessments and related interest, with recovery needing distinct evidence |
| Next | Grievances, service standards and escalation | quality_complaints does not establish complete EPFiGMS/CPGRAMS coverage |
| Next | Incentive and enrolment schemes | Separate PMVBRY, ABRY and PMRPY histories by scheme and period |
| Next | Staff pay fixation, increments and financial progression | Recruitment/promotion overlaps MACP/NFU, requiring separate matters or carefully scoped histories |
| Next | Staff leave, bonus and retirement benefits | Keep staff CCS/NPS questions distinct from EPS member pensions |
| Later | Procurement, financial control, asset disposal and works | Hardware norms and delegation are existing partial coverage |
| Later | Staff conduct, discipline, representations and appeals | APAR/vigilance is existing partial coverage |

Prepare a common instrument register for old/new schemes and transition evidence. The register must keep source edition, issue date, commencement evidence and applicability limitations separate. It should support histories as they are built and need not postpone EDLI or Form 10C.

A member's death can lead to three separate benefit questions. Shared evidence and cross-links can expose those questions without collapsing EPF balance, EPS survivor pension and EDLI insurance into a single entitlement.

Title searches produce false positives such as training nominations and staff family-pension DA orders. Additional keyword counts were therefore not used as readiness measures.

CBT/EC meetings, annual reports, payroll statistics, individual transfer orders and parliamentary replies belong in searchable document collections with provenance. Extract policy decisions only with linked operative orders or appropriate evidence limitations. They do not all need policy routes.

Public leads include the issuer's EDLI manual (death-claim and nomination sections), the inoperative-account SOP leads in the catalogue and government-hosted PMVBRY guidelines. This remains a scope recommendation and no new histories were registered.

* [EDLI manual](https://pdunass.epfo.gov.in/wp-content/uploads/pdunass-documents/research/manuals/edli-manual.pdf)
* [Government-hosted PMVBRY guidelines](https://pmfme.mofpi.gov.in/massets/documents/contact-details/Guidelines_PMVBRY.pdf)
