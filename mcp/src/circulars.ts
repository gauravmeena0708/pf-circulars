import { z } from "zod";

const archiveDataUrl = "https://gauravmeena0708.github.io/pf-circulars/data/";

export const searchInput = z.object({
	query: z
		.string()
		.trim()
		.min(1)
		.max(200)
		.describe("Keywords from a title or PDF, or a circular number"),
	financial_year: z
		.string()
		.regex(/^(?:\d{4}-\d{4}|Unknown)$/)
		.optional()
		.describe("Financial year, such as 2026-2027, or Unknown"),
	division: z
		.string()
		.trim()
		.min(1)
		.max(100)
		.optional()
		.describe("Exact division name, such as Compliance"),
	limit: z.number().int().min(1).max(20).default(10),
	include_excerpts: z
		.boolean()
		.default(false)
		.describe("Include extracted PDF text with its source page when available"),
});

type CatalogRow = [
	serialNumber: string,
	title: string,
	number: string,
	date: string,
	hindiPdf: string | null,
	englishPdf: string | null,
	year: string,
	textSource: 0 | 1 | 2,
	division: string,
];
type Manifest = { version: number; build_id: string; buckets: string[] };
type Catalog = { version: number; build_id: string; documents: CatalogRow[] };
type PdfRecord = {
	ocr_content: string;
	method?: string;
	page_spans?: [page: number, start: number, end: number][];
	total_pages?: number | string;
	pages_indexed?: number | string;
	pdf_copy_url?: string;
};

function normalize(value: string) {
	return value
		.normalize("NFKC")
		.toLowerCase()
		.replace(/ß/g, "ss")
		.replace(/ς/g, "σ")
		.replace(/&(?:amp|quot|apos|nbsp|lt|gt|#\d+|#x[\da-f]+);/gi, " ")
		.replace(/[^\p{L}\p{M}\p{N}]+/gu, " ")
		.trim();
}

async function readArchiveJson<T>(filename: string): Promise<T> {
	const response = await fetch(new URL(filename, archiveDataUrl), {
		signal: AbortSignal.timeout(12_000),
	});
	if (!response.ok) throw new Error(`${filename} returned HTTP ${response.status}`);
	return response.json<T>();
}

async function findIndexedDocuments(terms: string[], manifest: Manifest) {
	const buckets = new Map<string, string[]>();
	for (const term of terms) {
		const bucket = /^[a-z0-9]/.test(term) ? term[0] : "other";
		if (!manifest.buckets.includes(bucket)) return new Set<number>();
		const group = buckets.get(bucket) ?? [];
		group.push(term);
		buckets.set(bucket, group);
	}

	const postings = await Promise.all(
		[...buckets].map(async ([bucket, group]) => {
			const lists = await readArchiveJson<Record<string, number[]>>(
				`search/postings-${bucket}.json?build=${manifest.build_id}`,
			);
			return group.map((term) =>
				Object.prototype.hasOwnProperty.call(lists, term) ? lists[term] : [],
			);
		}),
	);

	const [smallest, ...rest] = postings.flat().sort((a, b) => a.length - b.length);
	if (!smallest?.length) return new Set<number>();
	const otherSets = rest.map((list) => new Set(list));
	return new Set(smallest.filter((id) => otherSets.every((set) => set.has(id))));
}

function dateKey(date: string) {
	const match = /^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})$/.exec(date?.trim());
	if (!match) return 0;
	const [, day, month, year] = match;
	return Number(year) * 10_000 + Number(month) * 100 + Number(day);
}

function excerptFor(
	record: PdfRecord,
	link: string,
	year: string,
	rawQuery: string,
	terms: string[],
) {
	const body = record.ocr_content;
	const codePoints = record.page_spans?.length ? Array.from(body) : [];
	const pages =
		record.page_spans?.map(([page, start, end]) => ({
			page,
			text: codePoints.slice(start, end).join(""),
		})) ?? [];
	let bestPage = pages[0];
	let bestScore = -1;
	const phrase = ` ${normalize(rawQuery)} `;

	for (const page of pages) {
		const normalized = ` ${normalize(page.text)} `;
		const phraseScore = normalized.includes(phrase) ? terms.length : 0;
		const score = phraseScore + terms.filter((term) => normalized.includes(` ${term} `)).length;
		if (score > bestScore) {
			bestPage = page;
			bestScore = score;
		}
	}

	const clean = (bestPage?.text ?? body).replace(/\s+/g, " ").trim();
	const lower = clean.toLowerCase();
	let match = lower.indexOf(rawQuery.toLowerCase());
	if (match < 0)
		match = terms.map((term) => lower.indexOf(term)).find((position) => position >= 0) ?? 0;
	const start = Math.max(0, match - 100);
	const end = start + 600;
	const excerpt = `${start ? "…" : ""}${clean.slice(start, end).trim()}${clean.length > end ? "…" : ""}`;
	const excerptUrl = new URL(record.pdf_copy_url ?? link);
	if (bestPage) excerptUrl.hash = `page=${bestPage.page}`;
	const archiveUrl = new URL("../", archiveDataUrl);
	archiveUrl.searchParams.set("fy", year);
	archiveUrl.searchParams.set("doc", link.split(/[?#]/, 1)[0].split("/").pop() ?? "");

	return {
		excerpt,
		excerpt_pdf_link: link,
		excerpt_page: bestPage?.page ?? null,
		excerpt_page_link: excerptUrl.href,
		excerpt_archive_link: archiveUrl.href,
		pages_indexed: Number(record.pages_indexed) || undefined,
		total_pages: Number(record.total_pages) || undefined,
	};
}

export async function searchCirculars(input: z.output<typeof searchInput>) {
	const query = normalize(input.query);
	if (!query) throw new Error("Enter keywords or a circular number with letters or digits.");
	const terms = [...new Set(query.split(" "))];
	// The archive's postings omit single-character terms.
	const indexedTerms = terms.filter((term) => Array.from(term).length >= 2);
	const manifest = await readArchiveJson<Manifest>("search/manifest.json");
	if (manifest.version !== 2 || !/^[a-f0-9]{64}$/.test(manifest.build_id)) {
		throw new Error("Unsupported archive search index.");
	}
	const [catalog, indexedIds] = await Promise.all([
		readArchiveJson<Catalog>(`search/catalog.json?build=${manifest.build_id}`),
		findIndexedDocuments(indexedTerms, manifest),
	]);
	if (catalog.version !== manifest.version || catalog.build_id !== manifest.build_id) {
		throw new Error("Archive search data is refreshing. Try again shortly.");
	}

	const division = input.division?.toLowerCase();
	const phrase = ` ${query} `;
	const matches = [];
	for (const [id, row] of catalog.documents.entries()) {
		const [, title, number, date, , , year, , rowDivision] = row;
		if (input.financial_year && year !== input.financial_year) continue;
		if (division && rowDivision.trim().toLowerCase() !== division) continue;

		const normalizedNumber = normalize(number ?? "");
		const normalizedTitle = ` ${normalize(title ?? "")} `;
		const metadata = `${normalizedTitle}${normalizedNumber} `;
		const metadataMatch = terms.every((term) => metadata.includes(` ${term} `));
		const indexMatch = indexedIds.has(id);
		if (!metadataMatch && !indexMatch) continue;

		let rank = metadataMatch ? 1 : 0;
		if (normalizedNumber === query) rank = 4;
		else if (` ${normalizedNumber} `.includes(phrase)) rank = 3;
		else if (normalizedTitle.includes(phrase)) rank = 2;
		matches.push({ row, rank, date: dateKey(date) });
	}

	const results = matches
		.sort((a, b) => b.rank - a.rank || b.date - a.date)
		.slice(0, input.limit)
		.map(({ row }) => {
			const [, title, number, date, hindiPdf, englishPdf, year, , division] = row;
			return {
				financial_year: year,
				title,
				circular_no: number,
				date,
				division,
				english_pdf_link: englishPdf,
				hindi_pdf_link: hindiPdf,
			};
		});

	const response = { total_matches: matches.length, results };
	if (!input.include_excerpts) return response;

	const excerpts = new Map<(typeof results)[number], ReturnType<typeof excerptFor>>();
	const unavailableYears = [];
	const resultsWithPdfs = results.filter((row) => row.english_pdf_link || row.hindi_pdf_link);
	for (const year of new Set(resultsWithPdfs.map((row) => row.financial_year))) {
		let index: Record<string, PdfRecord>;
		try {
			index = await readArchiveJson<Record<string, PdfRecord>>(`index-${year}.json`);
		} catch {
			unavailableYears.push(year);
			continue;
		}

		for (const row of resultsWithPdfs.filter((row) => row.financial_year === year)) {
			for (const link of [row.english_pdf_link, row.hindi_pdf_link]) {
				const record = link ? index[link] : undefined;
				if (
					link &&
					record?.ocr_content?.trim() &&
					record.method !== "failed" &&
					!record.ocr_content.startsWith("OCR_ERROR")
				) {
					excerpts.set(row, excerptFor(record, link, year, input.query, terms));
					break;
				}
			}
		}
	}

	return {
		...response,
		results: results.map((row) => ({ ...row, ...excerpts.get(row) })),
		...(unavailableYears.length ? { excerpt_unavailable_years: unavailableYears } : {}),
	};
}
