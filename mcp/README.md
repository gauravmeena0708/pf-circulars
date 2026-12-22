# EPFO Circular Archive MCP

## Connect to the public server

Use [the public endpoint](https://mcp.gauravmeena0708.workers.dev/mcp) in any MCP
client that supports Streamable HTTP. The server requires no sign-in or API key.

With the Codex CLI, run the following commands.

```sh
codex mcp add pf_circular --url https://mcp.gauravmeena0708.workers.dev/mcp
codex mcp list
```

Open a new Codex session and try asking it to find circular `10800` or show the
historical timeline of EPFO online claim filing and employer verification.

## Archive tools

`search_circulars` accepts title or PDF text keywords or a circular number. It returns the
match count and up to 20 results, with official English and Hindi PDF links
where available. Use `financial_year` (for example, `2026-2027`) and
`division` (for example, `Compliance`) to narrow the results. Exact circular
numbers rank first.

Set `include_excerpts` to `true` to include short excerpts from available
extracted text. When page offsets are available, each excerpt identifies its
PDF page and links directly to it. Older records can have document-level
excerpts. Search covers the indexed pages, usually the first two, and uses the
archive's published search index on GitHub Pages.

`get_policy_timeline` returns the historical online claims pilot. It includes
issue and effective dates, page evidence, and the specific instructions that
later circulars cited or put on hold. The data is in
[online-claims.json](../archive/data/policy/online-claims.json).

Example arguments

```json
{
	"query": "e-office downtime",
	"financial_year": "2026-2027",
	"limit": 3,
	"include_excerpts": true
}
```

## Manual of Accounting Procedure tools

The server also serves the EPFO Manual of Accounting Procedure (MAP), Parts I, II-A, II-B, III and IV (1997), and the
2024 Pension Manual and EDLI Manual (part `Pension` / `EDLI`, replacing III and II-B), with the
circulars linked to each paragraph. The data is in [archive/data/map](../archive/data/map) and is built in the pf-library repository
by `tools/build_bundle.py`.

- `search_map` finds MAP paragraphs and annexures by words or paragraph number, optionally within one part.
- `get_map_para` returns a paragraph with its sub-paragraphs, or a chapter, and the circulars that amend,
  supersede, clarify, apply or cite it, with official PDF links and the circular's own words.
- `map_history` returns the 1997 text of a paragraph followed by the circulars that change it, in date order.
- `get_circular_map_links` finds the MAP paragraphs that a circular is linked to.
- `search_circulars` results include `map_references` when a circular is linked to the MAP.

The MAP text is read from scanned copies by OCR, so check any quotation against the PDF page given. Part III is
the edition before the 2024 revision. Each part lists the paragraph numbers the scan could not read. The links
were read by one AI tool and checked by another; a history is not an official consolidated text.

## Local development

Run these commands from this directory for local development and deployment.

```sh
npm ci
npm test
npm run type-check
npm run dev
npm run deploy
```

The local MCP endpoint is `http://localhost:8787/mcp`.
