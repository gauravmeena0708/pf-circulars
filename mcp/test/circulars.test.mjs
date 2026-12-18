import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { test } from "node:test";
import { searchCirculars, searchInput } from "../src/circulars.ts";

test("finds the claims SOP by a PDF phrase containing a one-letter word", async (t) => {
	t.mock.method(globalThis, "fetch", async (url) => {
		const archivePath = url.pathname.replace(/^\/pf-circulars\//, "");
		const json = await readFile(new URL(`../../_site/${archivePath}`, import.meta.url), "utf8");
		return new Response(json);
	});

	const { results } = await searchCirculars(
		searchInput.parse({
			query: "allotment of a payment item number",
			financial_year: "2017-2018",
			include_excerpts: true,
		}),
	);

	const sop = results.find((result) => result.circular_no.endsWith("/10800"));
	assert.ok(sop, "The search should return circular 10800");
	assert.match(sop.excerpt, /allotment of a payment item number/i);
	assert.equal(sop.excerpt_page, 10);
	assert.equal(sop.total_pages, 16);
	assert.equal(new URL(sop.excerpt_page_link).hash, "#page=10");
});
