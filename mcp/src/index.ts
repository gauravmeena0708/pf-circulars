import { McpServer } from "@modelcontextprotocol/server";
import { createMcpHandler } from "agents/mcp/server";
import { z } from "zod";
import { searchCirculars, searchInput } from "./circulars";
import {
	circularLinksInput,
	circularMapLinks,
	getMapPara,
	mapHistory,
	mapReferencesByPdf,
	paraInput,
	searchMap,
	searchMapInput,
} from "./map";
import onlineClaimsTimeline from "../../archive/data/policy/online-claims.json";

function asResult(result: Record<string, unknown>) {
	return { content: [{ type: "text" as const, text: JSON.stringify(result) }], structuredContent: result };
}

function asError(what: string, error: unknown) {
	return {
		isError: true,
		content: [
			{ type: "text" as const, text: `${what} failed. ${error instanceof Error ? error.message : String(error)}` },
		],
	};
}

/** Add the MAP paragraphs each circular is linked to; search still works if the MAP data cannot be read. */
async function withMapReferences(result: Awaited<ReturnType<typeof searchCirculars>>) {
	try {
		const byPdf = await mapReferencesByPdf();
		return {
			...result,
			results: result.results.map((row) => {
				const refs = byPdf.get(row.english_pdf_link ?? "") ?? byPdf.get(row.hindi_pdf_link ?? "");
				return refs ? { ...row, map_references: refs } : row;
			}),
		};
	} catch {
		return result;
	}
}

function createServer() {
	const server = new McpServer({
		name: "EPFO Circular Archive",
		version: "1.0.0",
	});

	server.registerTool(
		"search_circulars",
		{
			description:
				"Search EPFO circular titles, reference numbers, and indexed PDF text. Returns original official links and optional excerpts with source pages where available. Results linked to the Manual of Accounting Procedure (MAP) list those MAP paragraphs.",
			inputSchema: searchInput,
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async (input) => {
			try {
				const result = await withMapReferences(await searchCirculars(input));
				return {
					content: [{ type: "text", text: JSON.stringify(result) }],
					structuredContent: result,
				};
			} catch (error) {
				return {
					isError: true,
					content: [
						{
							type: "text",
							text: `Circular search failed. ${error instanceof Error ? error.message : String(error)}`,
						},
					],
				};
			}
		},
	);

	server.registerTool(
		"get_policy_timeline",
		{
			description:
				"Get the curated historical timeline of EPFO online claim filing and verification, with page evidence and links between circulars.",
			inputSchema: z.object({}),
			annotations: { readOnlyHint: true },
		},
		async () => ({
			content: [{ type: "text", text: JSON.stringify(onlineClaimsTimeline) }],
			structuredContent: onlineClaimsTimeline,
		}),
	);

	server.registerTool(
		"search_map",
		{
			description:
				"Search the EPFO Manual of Accounting Procedure (MAP, Parts I, II-A, II-B, III and IV) by words or paragraph number. Returns paragraphs with their PDF page and how many circulars are linked to each. The text is read from scans by OCR.",
			inputSchema: searchMapInput,
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async (input) => {
			try {
				return asResult(await searchMap(input));
			} catch (error) {
				return asError("MAP search", error);
			}
		},
	);

	server.registerTool(
		"get_map_para",
		{
			description:
				"Get a MAP paragraph (with its sub-paragraphs) or a chapter, and the circulars that amend, supersede, clarify, apply or cite it, with official PDF links and the circular's own words.",
			inputSchema: paraInput,
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async (input) => {
			try {
				return asResult(await getMapPara(input));
			} catch (error) {
				return asError("MAP paragraph lookup", error);
			}
		},
	);

	server.registerTool(
		"map_history",
		{
			description:
				"Get the change history of a MAP paragraph or chapter: the 1997 text followed by the circulars that amend, supersede or clarify it, in date order. Not an official consolidated text.",
			inputSchema: paraInput,
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async (input) => {
			try {
				return asResult(await mapHistory(input));
			} catch (error) {
				return asError("MAP history", error);
			}
		},
	);

	server.registerTool(
		"get_circular_map_links",
		{
			description:
				"Find which MAP paragraphs a circular amends, supersedes, clarifies, applies or cites. Give its reference number, PDF file name or link, or words from its subject.",
			inputSchema: circularLinksInput,
			annotations: { readOnlyHint: true, openWorldHint: true },
		},
		async (input) => {
			try {
				return asResult(await circularMapLinks(input));
			} catch (error) {
				return asError("Circular MAP links lookup", error);
			}
		},
	);

	server.registerTool(
		"add",
		{ inputSchema: z.object({ a: z.number(), b: z.number() }) },
		async ({ a, b }) => ({
			content: [{ type: "text", text: String(a + b) }],
		}),
	);

	server.registerTool(
		"calculate",
		{
			inputSchema: z.object({
				operation: z.enum(["add", "subtract", "multiply", "divide"]),
				a: z.number(),
				b: z.number(),
			}),
		},
		async ({ operation, a, b }) => {
			let result: number;
			switch (operation) {
				case "add":
					result = a + b;
					break;
				case "subtract":
					result = a - b;
					break;
				case "multiply":
					result = a * b;
					break;
				case "divide":
					if (b === 0)
						return {
							content: [
								{
									type: "text",
									text: "Error: Cannot divide by zero",
								},
							],
						};
					result = a / b;
					break;
			}
			return { content: [{ type: "text", text: String(result) }] };
		},
	);

	return server;
}

const handler = createMcpHandler(createServer);

export default {
	fetch(request: Request, env: Env, ctx: ExecutionContext) {
		return handler(request, env, ctx);
	},
} satisfies ExportedHandler<Env>;
