# Chatbot orchestration review

The current application already routes policy questions, retrieves evidence, keeps an evidence packet, limits prompts and normalises streamed citations. The model runs through either direct Groq or the Hugging Face inference router. Provider access can remain while orchestration improves.

A useful next implementation is a bounded sequence that resolves the subject and date, retrieves evidence, checks coverage, optionally searches once more and produces an answer. Ambiguous questions should invite clarification before claiming a policy conclusion. The first implementation should keep the existing application components and provider clients.

Use structured output for a compact planning object containing the topic, cutoff, missing evidence and whether clarification is needed. Validate those fields against the policy registry. Never let generated fields override the user's cutoff or introduce source IDs. A deterministic local validator should check every cited source against the evidence packet and require physical provenance before reporting a page. Schema validity does not establish factual support.

Groq documents strict structured output support for gpt-oss-20b. Its documentation currently says structured outputs do not support streaming or tool use. A short nonstreaming planning call could precede the existing streamed answer. Hugging Face documents structured output support that depends on the selected model and provider. Check capabilities for the exact route before enabling it.

* [Groq structured outputs](https://console.groq.com/docs/structured-outputs)
* [Hugging Face structured outputs](https://huggingface.co/docs/inference-providers/en/guides/structured-output)

A graph framework can help if the application later needs resumable multi-step workflows. The immediate value comes from bounded retrieval, clarification and evidence validation. Additional model calls need a token budget and an independent answer evaluation before deployment. No provider or orchestration change was made during this review.

## Attached manpower poster

The supplied three-page poster is relevant to a staffing and workload research collection and to the file assistant. It is a derived analysis with estimates and proposed staffing norms. It provides broad source lists with no clickable links or source page numbers. Obtain its underlying annual-report tables, dated MIS, cadre restructuring report, Ministry approval and calculation sheet before promoting its figures into verified knowledge.

The proposal for about 23,240 additional posts, estimated effective establishments and UAN counts, and proposed cadre norms must remain labelled as proposals or estimates. Figures use different reporting periods and denominators, which need to accompany any comparison. Legal statements require separate checking against their cited originals.

The poster is not a dependency for statutory retrieval. It was reviewed locally and was not ingested into the shared corpus. The attachment directory is excluded from Git and Docker so future builds do not accidentally include a user upload. The poster's numerical and legal claims were not independently verified in this review.
