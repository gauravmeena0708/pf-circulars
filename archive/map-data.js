// Pure helpers for the Manual of Accounting Procedure page (map.html) and the MAP badges in the circular search.
// Data: data/map/ (built in pf-manuals by tools/build_bundle.py).
(function (root) {
    const CHANGES = ['amends', 'supersedes', 'clarifies'];
    const RELATION_ORDER = { amends: 0, supersedes: 1, clarifies: 2, follows: 3, cites: 4 };

    function normalize(value) {
        return String(value || '')
            .normalize('NFKC')
            .toLowerCase()
            .replace(/[^\p{L}\p{M}\p{N}.]+/gu, ' ')
            .replace(/(?<!\d)\.|\.(?!\d)/g, ' ')
            .trim();
    }

    function sameOrUnder(num, para) {
        return num === para || String(num).startsWith(`${para}.`);
    }

    // "map-part-1/14.6.4", "pension-manual/2.4.1" or "map-part-1/chapter 14" -> { part, para }
    function parseHash(hash) {
        const text = decodeURIComponent(String(hash || '').replace(/^#/, ''));
        const match = /^(map-part-[0-9a-z]+|pension-manual|edli-manual)(?:\/(.+))?$/.exec(text);
        return match ? { part: match[1], para: match[2] || null } : null;
    }

    function hashFor(part, para) {
        return `#${part}${para ? `/${encodeURIComponent(para).replace(/%20/g, ' ')}` : ''}`;
    }

    // Links by "part para"; links without a paragraph sit under "part *".
    function indexLinks(links) {
        const byPara = new Map();
        for (const link of links.links) {
            const key = `${link.part} ${link.para || '*'}`;
            if (!byPara.has(key)) byPara.set(key, []);
            byPara.get(key).push(link);
        }
        for (const list of byPara.values()) {
            list.sort((a, b) => (RELATION_ORDER[a.relation] ?? 9) - (RELATION_ORDER[b.relation] ?? 9));
        }
        return byPara;
    }

    // Circular PDF link -> [{ part, para, relation }], for badges on circular search rows.
    function referencesByPdf(links) {
        const byPdf = new Map();
        for (const link of links.links) {
            const circular = links.circulars[link.circular];
            for (const pdf of [circular && circular.english_pdf_link, circular && circular.hindi_pdf_link]) {
                if (!pdf) continue;
                if (!byPdf.has(pdf)) byPdf.set(pdf, []);
                const list = byPdf.get(pdf);
                if (!list.some(r => r.part === link.part && r.para === link.para && r.relation === link.relation)) {
                    list.push({ part: link.part, para: link.para, relation: link.relation });
                }
            }
        }
        for (const list of byPdf.values()) {
            list.sort((a, b) => (RELATION_ORDER[a.relation] ?? 9) - (RELATION_ORDER[b.relation] ?? 9));
        }
        return byPdf;
    }

    // Search one or more loaded parts; every query word must appear. A paragraph number ranks first.
    function search(parts, query, limit = 50) {
        const q = normalize(query);
        if (!q) return [];
        const terms = [...new Set(q.split(' '))].filter(t => t.length >= 2 || /\d/.test(t));
        const raw = String(query).trim();
        const hits = [];
        for (const part of parts) {
            for (const chapter of part.chapters) {
                const entries = [
                    ...chapter.items.map(item => ({ num: item.num, eId: item.eId, page: item.page, heading: '', text: item.text })),
                    ...chapter.annexures.map(a => ({ num: null, eId: a.eId, page: a.page, heading: a.title, text: a.text })),
                ];
                for (const entry of entries) {
                    const body = ` ${normalize(`${entry.heading} ${entry.text}`)} `;
                    const numberHit = entry.num !== null && entry.num === raw;
                    const matched = terms.filter(t => body.includes(` ${t} `)).length;
                    if (!numberHit && matched < terms.length) continue;
                    const rank = (numberHit ? 100 : 0) + (body.includes(` ${q} `) ? 10 : 0) + matched;
                    hits.push({ rank, part: part.id, short: part.short, chapter: chapter.n, chapterTitle: chapter.title, ...entry });
                }
            }
        }
        return hits.sort((a, b) => b.rank - a.rank).slice(0, limit);
    }

    // Changes (amends/supersedes/clarifies) to a paragraph and its sub-paragraphs, oldest first.
    function history(links, part, para) {
        return links.links
            .filter(l => l.part === part && CHANGES.includes(l.relation) && l.para && sameOrUnder(l.para, para))
            .map(l => ({ link: l, circular: links.circulars[l.circular], date: (links.circulars[l.circular] || {}).date_iso || '' }))
            .sort((a, b) => (a.date || '9999').localeCompare(b.date || '9999'));
    }

    function allChanges(links) {
        return links.links
            .filter(l => CHANGES.includes(l.relation))
            .map(l => ({ link: l, circular: links.circulars[l.circular], date: (links.circulars[l.circular] || {}).date_iso || '' }))
            .sort((a, b) => (b.date || '').localeCompare(a.date || ''));
    }

    const api = { CHANGES, normalize, sameOrUnder, parseHash, hashFor, indexLinks, referencesByPdf, search, history, allChanges };
    if (typeof module !== 'undefined' && module.exports) module.exports = api;
    root.MapData = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
