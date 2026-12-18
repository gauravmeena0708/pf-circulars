import { z } from "zod";

// The MAP bundle is built in pf-library (tools/build_bundle.py) and published under data/map/.
const mapDataUrl = "https://gauravmeena0708.github.io/pf-circulars/data/map/";

type Item = { num: string; eId: string; kind: string; page: number | null; text: string };
type Annexure = { eId: string; title: string; page: number | null; text: string };
type Chapter = {
	n: number;
	eId: string;
	title: string;
	pages: [number, number] | null;
	intro: string;
	items: Item[];
	annexures: Annexure[];
};
type Part = {
	version: number;
	id: string;
	short: string;
	title: string;
	edition: string;
	notice: string;
	known_gaps: string[];
	chapters: Chapter[];
};
type PartSummary = { id: string; short: string; title: string; edition: string; known_gaps: string[]; file: string };
type Manifest = {
	version: number;
	build_id: string;
	notice: string;
	parts: PartSummary[];
	files: Record<string, string>;
};
type Circular = {
	subject: string;
	ref_no: string;
	date: string;
	date_iso: string | null;
	kind: string | null;
	file: string;
	financial_year: string | null;
	english_pdf_link: string | null;
	hindi_pdf_link: string | null;
	in_archive: boolean;
};
type Link = {
	part: string;
	para: string | null;
	eId: string | null;
	relation: "amends" | "supersedes" | "clarifies" | "follows" | "cites";
	circular: string;
	circular_quote: string;
	change: string;
	note: string;
	confidence: string;
	read_by: string;
	checked_by: string;
};
type Links = { version: number; circulars: Record<string, Circular>; links: Link[] };

export const PART_IDS = [
	"map-part-1",
	"map-part-2a",
	"map-part-2b",
	"map-part-3",
	"map-part-4",
	"pension-manual",
	"edli-manual",
] as const;
const PART_ALIASES: Record<string, (typeof PART_IDS)[number]> = {
	"1": "map-part-1",
	i: "map-part-1",
	"2a": "map-part-2a",
	iia: "map-part-2a",
	"2b": "map-part-2b",
	iib: "map-part-2b",
	"3": "map-part-3",
	iii: "map-part-3",
	"4": "map-part-4",
	iv: "map-part-4",
	pension: "pension-manual",
	pensionmanual: "pension-manual",
	edli: "edli-manual",
	edlimanual: "edli-manual",
};
const CHANGES = new Set(["amends", "supersedes", "clarifies"]);

export function partId(value: string) {
	const key = value
		.toLowerCase()
		.replace(/^map[\s-]*/, "")
		.replace(/^part[\s-]*/, "")
		.replace(/[\s-]/g, "");
	const id = (PART_IDS as readonly string[]).includes(value.toLowerCase())
		? (value.toLowerCase() as (typeof PART_IDS)[number])
		: PART_ALIASES[key];
	if (!id) throw new Error(`Unknown MAP part "${value}". Use I, II-A, II-B, III, IV, Pension or EDLI.`);
	return id;
}

const partField = z
	.string()
	.trim()
	.min(1)
	.max(20)
	.describe(
		"MAP part: I, II-A, II-B, III or IV (1997 editions), or Pension / EDLI for the 2024 Pension and EDLI Manuals that replace III and II-B",
	);

export const searchMapInput = z.object({
	query: z.string().trim().min(1).max(200).describe("Words to find in the MAP text, or a paragraph number"),
	part: partField.optional(),
	limit: z.number().int().min(1).max(20).default(8),
});

export const paraInput = z.object({
	part: partField,
	number: z
		.string()
		.trim()
		.regex(/^(?:chapter\s+\d+|\d+(?:\.\d+){1,4})$/i)
		.describe("Paragraph number such as 14.6.4, or 'chapter 14'"),
});

export const circularLinksInput = z.object({
	circular: z
		.string()
		.trim()
		.min(2)
		.max(200)
		.describe("Circular reference number, PDF file name or official PDF link, or words from its subject"),
	limit: z.number().int().min(1).max(10).default(5),
});

// ---------------------------------------------------------------- data loading

async function readMapJson<T>(filename: string): Promise<T> {
	const response = await fetch(new URL(filename, mapDataUrl), { signal: AbortSignal.timeout(12_000) });
	if (!response.ok) throw new Error(`MAP data ${filename} returned HTTP ${response.status}`);
	return response.json<T>();
}

async function manifest() {
	const m = await readMapJson<Manifest>("manifest.json");
	if (m.version !== 1 || !/^[a-f0-9]{64}$/.test(m.build_id)) throw new Error("Unsupported MAP data version.");
	return m;
}

function loadPart(m: Manifest, id: string) {
	const file = m.parts.find((p) => p.id === id)?.file;
	if (!file) throw new Error(`MAP part ${id} is not published.`);
	return readMapJson<Part>(`${file}?build=${m.files[file] ?? m.build_id}`);
}

function loadLinks(m: Manifest) {
	return readMapJson<Links>(`links.json?build=${m.files["links.json"] ?? m.build_id}`);
}

/** Circular-to-MAP links for one circular PDF link; used to enrich circular search results. */
export async function mapReferencesByPdf() {
	const links = await loadLinks(await manifest());
	const byPdf = new Map<string, { part: string; para: string | null; relation: string }[]>();
	for (const link of links.links) {
		const c = links.circulars[link.circular];
		for (const pdf of [c?.english_pdf_link, c?.hindi_pdf_link]) {
			if (!pdf) continue;
			const list = byPdf.get(pdf) ?? [];
			list.push({ part: link.part, para: link.para, relation: link.relation });
			byPdf.set(pdf, list);
		}
	}
	return byPdf;
}

// ---------------------------------------------------------------- helpers

function normalize(value: string) {
	return value
		.normalize("NFKC")
		.toLowerCase()
		.replace(/[^\p{L}\p{M}\p{N}.]+/gu, " ")
		.replace(/(?<!\d)\.|\.(?!\d)/g, " ")
		.trim();
}

function excerpt(text: string, terms: string[], size = 400) {
	const clean = text.replace(/\s+/g, " ").trim();
	const lower = clean.toLowerCase();
	const hit = terms.map((t) => lower.indexOf(t)).find((i) => i >= 0) ?? 0;
	const start = Math.max(0, hit - 80);
	return `${start ? "…" : ""}${clean.slice(start, start + size)}${clean.length > start + size ? "…" : ""}`;
}

function sameOrUnder(num: string, para: string) {
	return num === para || num.startsWith(`${para}.`);
}

function chapterOf(para: string) {
	return Number(/^chapter\s+(\d+)$/i.exec(para)?.[1] ?? para.split(".")[0]);
}

function linkView(link: Link, circulars: Record<string, Circular>) {
	const c = circulars[link.circular];
	return {
		map_para: link.para ?? "(part as a whole)",
		relation: link.relation,
		circular: c
			? {
					subject: c.subject,
					ref_no: c.ref_no,
					date: c.date,
					file: c.file,
					english_pdf_link: c.english_pdf_link,
					hindi_pdf_link: c.hindi_pdf_link,
					in_archive: c.in_archive,
				}
			: { id: link.circular },
		what_changes: link.change || undefined,
		circular_quote: link.circular_quote,
		note: link.note || undefined,
		confidence: link.confidence,
		read_by: link.read_by,
		checked_by: link.checked_by,
	};
}

function partHeader(p: Part) {
	return { part: p.short, title: p.title, edition: p.edition, notice: p.notice };
}

// ---------------------------------------------------------------- tools

export async function searchMap(input: z.output<typeof searchMapInput>) {
	const m = await manifest();
	const ids = input.part ? [partId(input.part)] : m.parts.map((p) => p.id);
	const query = normalize(input.query);
	if (!query) throw new Error("Enter words or a paragraph number.");
	const terms = [...new Set(query.split(" "))].filter((t) => t.length >= 2 || /\d/.test(t));
	const [parts, links] = await Promise.all([Promise.all(ids.map((id) => loadPart(m, id))), loadLinks(m)]);
	const linkCount = new Map<string, number>();
	for (const l of links.links) {
		if (l.para) linkCount.set(`${l.part} ${l.para}`, (linkCount.get(`${l.part} ${l.para}`) ?? 0) + 1);
	}

	const hits = [];
	for (const p of parts) {
		for (const c of p.chapters) {
			const entries = [
				...c.items.map((i) => ({ num: i.num, eId: i.eId, page: i.page, heading: "", text: i.text })),
				...c.annexures.map((a) => ({ num: null, eId: a.eId, page: a.page, heading: a.title, text: a.text })),
			];
			for (const e of entries) {
				const body = ` ${normalize(`${e.heading} ${e.text}`)} `;
				const numberHit = e.num !== null && e.num === input.query.trim();
				const matched = terms.filter((t) => body.includes(` ${t} `)).length;
				if (!numberHit && matched < terms.length) continue;
				const rank = (numberHit ? 100 : 0) + (body.includes(` ${query} `) ? 10 : 0) + matched;
				hits.push({ rank, p, c, e });
			}
		}
	}
	hits.sort((a, b) => b.rank - a.rank);
	return {
		notice: m.notice,
		total_matches: hits.length,
		results: hits.slice(0, input.limit).map(({ p, c, e }) => ({
			part: p.short,
			part_id: p.id,
			chapter: `${c.n}. ${c.title}`,
			para: e.num ?? undefined,
			annexure: e.num === null ? e.heading.slice(0, 120) : undefined,
			eId: e.eId,
			pdf_page: e.page,
			excerpt: excerpt(e.text, terms),
			linked_circulars: e.num ? (linkCount.get(`${p.id} ${e.num}`) ?? 0) : undefined,
		})),
	};
}

export async function getMapPara(input: z.output<typeof paraInput>) {
	const m = await manifest();
	const id = partId(input.part);
	const [p, links] = await Promise.all([loadPart(m, id), loadLinks(m)]);
	const para = input.number.toLowerCase().replace(/\s+/g, " ");
	const chapter = p.chapters.find((c) => c.n === chapterOf(para));
	if (!chapter) throw new Error(`${p.short} has no chapter ${chapterOf(para)}.`);
	const isChapter = para.startsWith("chapter");
	const items = isChapter ? chapter.items : chapter.items.filter((i) => sameOrUnder(i.num, para));
	if (!isChapter && !items.length) {
		const gap = p.known_gaps.some((g) => g.includes(para));
		throw new Error(
			`${p.short} paragraph ${para} was not found${gap ? " (it is in the list of numbers the scan could not read)" : ""}.`,
		);
	}
	const related = links.links.filter(
		(l) => l.part === id && (isChapter ? chapterOf(l.para ?? "0") === chapter.n : l.para && sameOrUnder(l.para, para)),
	);
	const chapterLinks = isChapter
		? []
		: links.links.filter((l) => l.part === id && l.para === `chapter ${chapter.n}`);
	return {
		...partHeader(p),
		chapter: `${chapter.n}. ${chapter.title}`,
		chapter_pages: chapter.pages,
		...(isChapter ? { intro: chapter.intro || undefined, annexures: chapter.annexures.map((a) => a.title) } : {}),
		text: (isChapter ? items.slice(0, 60) : items).map((i) => ({
			para: i.num,
			eId: i.eId,
			pdf_page: i.page,
			text: i.text,
		})),
		...(isChapter && items.length > 60 ? { text_truncated: `${items.length - 60} more paragraphs; ask for them by number.` } : {}),
		changes: related.filter((l) => CHANGES.has(l.relation)).map((l) => linkView(l, links.circulars)),
		other_circulars: related.filter((l) => !CHANGES.has(l.relation)).map((l) => linkView(l, links.circulars)),
		chapter_level_circulars: chapterLinks.map((l) => linkView(l, links.circulars)),
	};
}

export async function mapHistory(input: z.output<typeof paraInput>) {
	const m = await manifest();
	const id = partId(input.part);
	const [p, links] = await Promise.all([loadPart(m, id), loadLinks(m)]);
	const para = input.number.toLowerCase().replace(/\s+/g, " ");
	const isChapter = para.startsWith("chapter");
	const chapter = p.chapters.find((c) => c.n === chapterOf(para));
	const original = chapter?.items.find((i) => i.num === para);
	const events = links.links
		.filter(
			(l) =>
				l.part === id &&
				CHANGES.has(l.relation) &&
				(isChapter ? chapterOf(l.para ?? "0") === chapterOf(para) : l.para && sameOrUnder(l.para, para)),
		)
		.map((l) => ({ link: l, date: links.circulars[l.circular]?.date_iso ?? "" }))
		.sort((a, b) => (a.date || "9999").localeCompare(b.date || "9999"));
	return {
		...partHeader(p),
		para,
		caution:
			"A history assembled from machine-read links, not an official consolidated text. Read each circular before relying on it.",
		original: original
			? { as_of: p.edition, pdf_page: original.page, text: original.text }
			: { as_of: p.edition, text: isChapter ? `Chapter ${chapter?.n}: ${chapter?.title}` : "Paragraph text not found in the scan." },
		changes: events.map(({ link, date }) => ({ date: date || "date unknown", ...linkView(link, links.circulars) })),
	};
}

export async function circularMapLinks(input: z.output<typeof circularLinksInput>) {
	const m = await manifest();
	const links = await loadLinks(m);
	const q = input.circular.trim().toLowerCase();
	const words = normalize(q).split(" ").filter(Boolean);
	const scored = Object.entries(links.circulars)
		.map(([id, c]) => {
			const pdfs = [c.english_pdf_link, c.hindi_pdf_link].filter(Boolean).map((u) => u!.toLowerCase());
			let rank = 0;
			if (pdfs.includes(q) || c.file.toLowerCase() === q) rank = 4;
			else if (c.ref_no && normalize(c.ref_no) === normalize(q)) rank = 3;
			else if (c.ref_no && ` ${normalize(c.ref_no)} `.includes(` ${normalize(q)} `)) rank = 2;
			else if (words.every((w) => ` ${normalize(c.subject)} `.includes(` ${w} `))) rank = 1;
			return { id, c, rank };
		})
		.filter((x) => x.rank > 0)
		.sort((a, b) => b.rank - a.rank || (b.c.date_iso ?? "").localeCompare(a.c.date_iso ?? ""))
		.slice(0, input.limit);
	const parts = new Map(m.parts.map((p) => [p.id, p.short]));
	return {
		notice: m.notice,
		total_matches: scored.length,
		results: scored.map(({ id, c }) => ({
			subject: c.subject,
			ref_no: c.ref_no,
			date: c.date,
			english_pdf_link: c.english_pdf_link,
			hindi_pdf_link: c.hindi_pdf_link,
			map_links: links.links
				.filter((l) => l.circular === id)
				.map((l) => ({
					part: parts.get(l.part) ?? "MAP (part not named)",
					para: l.para ?? undefined,
					relation: l.relation,
					what_changes: l.change || undefined,
					circular_quote: l.circular_quote,
					confidence: l.confidence,
				})),
		})),
	};
}
