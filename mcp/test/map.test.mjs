import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { beforeEach, test } from "node:test";
import {
	circularLinksInput,
	circularMapLinks,
	getMapPara,
	mapHistory,
	paraInput,
	partId,
	searchMap,
	searchMapInput,
} from "../src/map.ts";

beforeEach((t) => {
	t.mock.method(globalThis, "fetch", async (url) => {
		const archivePath = url.pathname.replace(/^\/pf-circulars\//, "");
		const json = await readFile(new URL(`../../_site/${archivePath}`, import.meta.url), "utf8");
		return new Response(json);
	});
});

test("part names and aliases", () => {
	assert.equal(partId("II-A"), "map-part-2a");
	assert.equal(partId("part iii"), "map-part-3");
	assert.equal(partId("map-part-4"), "map-part-4");
	assert.equal(partId("Pension"), "pension-manual");
	assert.equal(partId("edli-manual"), "edli-manual");
	assert.throws(() => partId("V"), /Unknown MAP part/);
});

test("search finds overpayment paragraphs in Part I", async () => {
	const r = await searchMap(searchMapInput.parse({ query: "overpayment review committee", part: "I" }));
	assert.ok(r.total_matches > 0);
	assert.ok(r.results.some((x) => x.para?.startsWith("14.6")), JSON.stringify(r.results.map((x) => x.para)));
	assert.match(r.notice, /OCR/);
});

test("search by paragraph number ranks that paragraph first", async () => {
	const r = await searchMap(searchMapInput.parse({ query: "14.6.4" }));
	assert.equal(r.results[0].para, "14.6.4");
	assert.equal(r.results[0].part, "Part I");
});

test("paragraph lookup returns the text and the circulars that change it", async () => {
	const r = await getMapPara(paraInput.parse({ part: "I", number: "14.6.4" }));
	assert.equal(r.text[0].para, "14.6.4");
	assert.ok(r.text[0].pdf_page > 0);
	assert.ok(r.changes.length >= 2);
	assert.ok(r.changes.every((c) => ["amends", "supersedes", "clarifies"].includes(c.relation)));
	assert.ok(r.changes.some((c) => c.circular.english_pdf_link?.startsWith("https://")));
});

test("an unread paragraph number says it is a known gap", async () => {
	await assert.rejects(getMapPara(paraInput.parse({ part: "II-B", number: "2.7" })), /could not read/);
});

test("history is in date order and starts from the 1997 text", async () => {
	const r = await mapHistory(paraInput.parse({ part: "I", number: "14.6" }));
	const dates = r.changes.map((c) => c.date).filter((d) => d !== "date unknown");
	assert.deepEqual(dates, [...dates].sort());
	assert.ok(dates.length >= 3);
	assert.match(r.caution, /not an official consolidated text/);
});

test("circular lookup by subject words finds its MAP links", async () => {
	const r = await circularMapLinks(circularLinksInput.parse({ circular: "Over Payment Review Committee" }));
	assert.ok(r.results.length >= 1);
	assert.ok(r.results[0].map_links.some((l) => l.para === "14.6.2"));
});
