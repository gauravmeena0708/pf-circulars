# Research opportunities

## 1. What is already known (checked, December 2026)

Version-aware and time-aware legal retrieval is an active area. A brief search found, among others:

- **VersionRAG** (arXiv 2510.08109): version-aware RAG; on 547 questions over five amended UK Acts, flat retrieval
  answered about a quarter correctly and the version-aware method about three quarters.
- **FiscalQA Pro / temporal misgrounding** (arXiv 2608.09393): 32,436 French tax article-versions over 93 years;
  static RAG retrieved the date-applicable version 0% of the time, a date-conditioned retriever 98.3%.
- **Temporal failure modes in statutory QA** (arXiv 2605.23497): 312 expert-validated German questions; RAG with
  as-of filtering beats vanilla LLMs on legal basis and version.
- **LegalSearch-R1** (arXiv 2605.25920): Chinese statutes with validity windows, RL for temporal consistency.
- **SAT-Graph RAG** (arXiv 2505.00039): ontology separating abstract legal works from dated expressions.
- **Supersedes edges in a regulatory graph** (arXiv 2604.14220) and **law-in-force retrieval** (AACL 2026,
  `2026.aacl-long.42`): authority match + validity at the operative date + supporting text.

These are preprints and their numbers were not verified here. The common lesson is robust: **filtering by the as-of
date and modelling versions beats flat retrieval by a wide margin**, and it does not need recursion or extraction.
Claims of novelty must therefore not rest on "temporal RAG" as such.

## 2. What seems less covered (hypotheses to check further)

Those works mostly assume **consolidated statutes with explicit versions** (each article has dated versions). EPFO's
administrative layer is different:

1. **Unconsolidated instruments.** Circulars amend other circulars, schemes and manuals partially, often by reference
   ("in partial modification of circular No. … dated …"), without a consolidated text. The applicable rule at a date is
   a composition of several documents. Retrieval must find the *set*, not a version.
2. **Mixed authority.** Act > Scheme (Gazette) > Manual > Head Office circular > clarification/FAQ. A circular cannot
   override a scheme paragraph; a clarification may narrow a circular. Law-in-force work touches authority, but not this
   administrative hierarchy.
3. **Bilingual, OCR-noisy sources** (English/Hindi copies of the same instruction, partly scanned).
4. **Recursive dense retrieval for amendment chains.** RDR learns "retrieve the next document given what was found";
   whether that skill, trained on Wikipedia bridges, finds *amending* documents is untested. A clean experiment:
   RDR vs explicit citation-following (arm K) vs date filtering, on the same verified evidence sets.
5. **Human-verified relationship extraction at scale.** This project's curated histories accept a relationship only
   when its quote is found on the page (`source_checked`). A pipeline in which a model *proposes* AMENDS/SUPERSEDES edges
   with a quote and an automatic page check *accepts* them, measured against the 214 hand-checked edges, would be a
   useful and honest contribution: precision of accepted edges, recall against curated ones, and the effect on
   retrieval.

## 3. Representing evolving instructions

| Option | Fit |
| --- | --- |
| Structured metadata on passages (issue date, effective date, authority level, document id, paragraph id) | **Do first.** Enables as-of filtering in every backend; issue date exists, effective date and authority do not |
| Relational table of relationships (source, target, type, scope, quote, page, verification, effective_from/until) | **Do second.** This is what `policy.json` already holds per collection; a corpus-wide table generalises it |
| Knowledge graph database | Not needed: the relationship table is small (thousands of edges) and queries are one or two hops |
| Natural-language propositions / triples (LatentGraphRAG) | Retrieval aid only; never evidence; high cost |
| Vector embeddings of relationships | Not useful for enforcement |
| Temporal graph / formal rules (e.g. Catala) | Long term, for a few computable rules (EPS service and pension formulae); not for retrieval |
| **Hybrid**: metadata + relationship table for enforcement, dense/BM25 for finding, curated histories for checked topics | **Recommended** |

Relationship vocabulary, mapped to what exists: AMENDS → `partially_modifies`; SUPERSEDES → `supersedes`;
PARTIALLY_SUPERSEDES → `partially_modifies` with scope; CLARIFIES → `clarifies`; REFERS_TO → `references`; new types
worth adding: EXCEPTION_TO, EFFECTIVE_FROM/UNTIL (already fields, not edges), APPLIES_TO (establishment class, member
category), DERIVES_AUTHORITY_FROM (circular → scheme paragraph), DEFINES, PRESCRIBES_PROCEDURE. Each edge keeps source
document, page, quote, verification status and extraction confidence.

## 4. Relevant vs applicable

A document is *semantically relevant* if it discusses the matter. It is *legally applicable* at date t to case c if:
it was issued (and in force) by t; no later instruction issued by t supersedes it for c; its authority is not
overridden by a higher instrument in force at t; its conditions (member category, establishment type, period of
service) cover c; and any exception elsewhere does not exclude c. Retrieval can enforce the first two with metadata and
the relationship table; authority with a level field; conditions and exceptions need reading and should be surfaced to
the answer model and the reader, not decided silently. The system should say "applicable as far as checked" and list
what it could not check — as the curated route already does with coverage and limitations.

## 5. Candidate contributions (pending a fuller literature review)

1. An **EPFO administrative-instruction benchmark**: verified evidence *sets* with superseded distractors and as-of
   dates, English and Hindi, built from source-checked relationships (scaffold in `benchmark/`).
2. **Learned recursion vs explicit citation following vs date filtering** for amendment chains in unconsolidated
   administrative law, compute-matched.
3. **Verified relationship extraction**: model-proposed edges accepted only on an on-page quote check, evaluated against
   hand-checked edges, and its effect on applicability errors.
4. An **applicability error taxonomy** for administrative RAG (superseded cited as current, not-yet-issued evidence,
   authority inversion, missed exception, condition mismatch), measured on real answers.
