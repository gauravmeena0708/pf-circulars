// Manual of Accounting Procedure page: browse the five parts, see the circulars linked to each paragraph.
(function () {
    const D = window.MapData;
    const $ = id => document.getElementById(id);
    const state = { manifest: null, links: null, byPara: null, parts: new Map(), part: null, chapter: null, onlyLinked: false };
    const RELATION_LABEL = { amends: 'Amends', supersedes: 'Supersedes', clarifies: 'Clarifies', follows: 'Applies', cites: 'Cites' };

    const esc = (value = '') => String(value).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#039;' })[c]);

    // OCR text keeps the printed line breaks; join wrapped lines but keep list items on their own line.
    function prose(text) {
        return esc(String(text || '').trim())
            .replace(/\n(?!\s*(?:\(?[a-z0-9ivx]{1,4}\)|[-•*]|\d+\.\s))/gi, ' ')
            .replace(/\n/g, '<br>');
    }

    function showDate(iso, raw) {
        if (!iso) return raw ? esc(raw) : 'date unknown';
        const [y, m, d] = iso.split('-');
        return d ? `${d}.${m}.${y}` : m ? `${m}.${y}` : y;
    }

    function archiveLink(c) {
        if (!c || !c.in_archive) return null;
        const pdf = c.english_pdf_link || c.hindi_pdf_link || '';
        const doc = pdf.split(/[?#]/, 1)[0].split('/').pop();
        const params = new URLSearchParams({ doc });
        if (c.financial_year) params.set('fy', c.financial_year);
        return `index.html?${params}`;
    }

    async function getJson(path) {
        const response = await fetch(path);
        if (!response.ok) throw new Error(`${path} returned HTTP ${response.status}`);
        return response.json();
    }

    async function loadPart(id) {
        if (!state.parts.has(id)) {
            const meta = state.manifest.parts.find(p => p.id === id);
            if (!meta) throw new Error(`Unknown part ${id}`);
            state.parts.set(id, await getJson(`data/map/${meta.file}?build=${state.manifest.files[meta.file] || state.manifest.build_id}`));
        }
        return state.parts.get(id);
    }

    // ------------------------------------------------------------ rendering pieces

    function relationPill(relation) {
        return `<span class="rel rel-${esc(relation)}">${esc(RELATION_LABEL[relation] || relation)}</span>`;
    }

    // A checked later circular in a curated history changes this circular: say so, without judging the paragraph.
    function laterNote(id) {
        const later = (state.later || {})[id];
        if (!later || !later.length) return '';
        const verb = { supersedes: 'states it supersedes', partially_modifies: 'states it partly modifies' };
        return `<div class="later-change" role="note"><strong>⚠ A later circular records a change to this one; check both.</strong>
            <ul>${later.map(l => `<li><span class="mono">${showDate(l.issued_on, l.issued_on)}</span> ${esc(l.title)} ${verb[l.type] || esc(l.type)} it (quote checked)${l.scope ? `. Scope: ${esc(l.scope)}` : ''}.
                <a href="policies.html#${encodeURIComponent(l.policy)}/${encodeURIComponent(l.document)}">Policy history</a></li>`).join('')}</ul></div>`;
    }

    function linkRow(link) {
        const c = state.links.circulars[link.circular] || {};
        const archive = archiveLink(c);
        const pdf = c.english_pdf_link || c.hindi_pdf_link;
        const docs = [
            archive ? `<a href="${esc(archive)}">In archive</a>` : '',
            pdf ? `<a href="${esc(officialPdf(pdf).href)}" target="_blank" rel="noopener noreferrer" title="${esc(officialPdf(pdf).note)}">${officialPdf(pdf).kind === 'archived' ? 'Archived PDF' : 'Official PDF'} ↗</a>` : '',
            !c.in_archive ? '<span class="muted">Not in the archive catalogue</span>' : '',
        ].filter(Boolean).join(' · ');
        const what = link.change || link.note;
        return `
            <li class="link-row">
                <div class="link-head">${relationPill(link.relation)}
                    <span class="mono">${showDate(c.date_iso, c.date)}</span>
                    <strong>${esc(c.subject || c.file || 'Circular')}</strong>
                </div>
                <div class="link-meta">${c.ref_no ? `<span class="mono">${esc(c.ref_no)}</span> · ` : ''}${docs}</div>
                ${what ? `<p class="link-what">${esc(what)}</p>` : ''}
                ${laterNote(link.circular)}
                <details class="quote"><summary>Circular's words</summary><blockquote>${prose(link.circular_quote)}</blockquote></details>
                <div class="link-meta muted">Confidence ${esc(link.confidence)} · read by ${esc(link.read_by)}, checked by ${esc(link.checked_by)}</div>
            </li>`;
    }

    function linkSummary(list) {
        const counts = {};
        for (const l of list) counts[l.relation] = (counts[l.relation] || 0) + 1;
        return Object.entries(counts).map(([r, n]) => `${n} ${(RELATION_LABEL[r] || r).toLowerCase()}`).join(', ');
    }

    function linksBlock(list, open, label = ['linked circular', 'linked circulars']) {
        if (!list || !list.length) return '';
        const changes = list.some(l => D.CHANGES.includes(l.relation));
        return `
            <details class="links${changes ? ' has-changes' : ''}"${open ? ' open' : ''}>
                <summary>${list.length} ${label[list.length === 1 ? 0 : 1]}: ${linkSummary(list)}</summary>
                <ul>${list.map(linkRow).join('')}</ul>
            </details>`;
    }

    function badges(list) {
        if (!list || !list.length) return '';
        const kinds = [...new Set(list.map(l => l.relation))];
        return kinds.map(relationPill).join('');
    }

    function paraLinks(partId, num) {
        return state.byPara.get(`${partId} ${num}`) || [];
    }

    function chapterLinkCount(partId, chapter) {
        let changes = 0, all = 0;
        for (const link of state.links.links) {
            if (link.part !== partId || !link.para) continue;
            const n = Number((/^chapter (\d+)$/.exec(link.para) || [])[1] || link.para.split('.')[0]);
            if (n !== chapter.n) continue;
            all += 1;
            if (D.CHANGES.includes(link.relation)) changes += 1;
        }
        return { changes, all };
    }

    // ------------------------------------------------------------ views

    function renderTabs(active) {
        const tabs = state.manifest.parts.map(p =>
            `<a class="tab${active === p.id ? ' active' : ''}" href="${D.hashFor(p.id)}" title="${esc(p.title)}">${esc(p.short)}</a>`);
        tabs.push(`<a class="tab${active === 'changes' ? ' active' : ''}" href="#changes">Changes by circulars</a>`);
        $('partTabs').innerHTML = tabs.join('');
    }

    function renderSidebar(part) {
        $('sidebar').hidden = false;
        $('sidebar').innerHTML = `
            <p class="side-title">${esc(part.short)}: chapters</p>
            <ol class="chapters">${part.chapters.map(c => {
                const n = chapterLinkCount(part.id, c);
                return `<li><a class="${state.chapter === c.n ? 'active' : ''}" href="${D.hashFor(part.id, `chapter ${c.n}`)}">
                    <span class="ch-n">${c.n}</span><span class="ch-t">${esc(c.title)}</span>
                    ${n.changes ? `<span class="count count-change" title="Links that amend, supersede or clarify">${n.changes}</span>` : ''}
                </a></li>`;
            }).join('')}</ol>`;
    }

    function renderChapter(part, chapterNo, focus) {
        const chapter = part.chapters.find(c => c.n === chapterNo) || part.chapters[0];
        state.chapter = chapter.n;
        renderSidebar(part);
        const partLinks = state.byPara.get(`${part.id} *`) || [];
        const chapterLinks = paraLinks(part.id, `chapter ${chapter.n}`);
        const items = chapter.items.filter(i => !state.onlyLinked || paraLinks(part.id, i.num).length);
        const pages = chapter.pages ? `PDF pages ${chapter.pages[0]}–${chapter.pages[1]}` : '';
        $('content').innerHTML = `
            <div class="part-head">
                <p class="eyebrow">${esc(part.short)} · ${esc(part.edition)}</p>
                <h1>${esc(part.title)}</h1>
                ${part.known_gaps.length ? `<details class="gaps"><summary>Known gaps in this part (${part.known_gaps.length})</summary><ul>${part.known_gaps.map(g => `<li>${esc(g)}</li>`).join('')}</ul></details>` : ''}
                ${chapter.n === part.chapters[0].n ? linksBlock(partLinks, false, ['circular linked to this part with no paragraph named', 'circulars linked to this part with no paragraph named']) : ''}
            </div>
            <section class="chapter">
                <h2><span class="ch-n">Chapter ${chapter.n}</span> ${esc(chapter.title)}</h2>
                <p class="muted">${pages}</p>
                ${linksBlock(chapterLinks, false, ['circular linked to the whole chapter', 'circulars linked to the whole chapter'])}
                ${chapter.intro && chapter.intro.trim() ? `<p class="intro">${prose(chapter.intro)}</p>` : ''}
                ${items.length ? items.map(i => {
                    const list = paraLinks(part.id, i.num);
                    const level = i.num.split('.').length;
                    return `
                        <article class="para level-${level}${i.kind === 'section' ? ' section' : ''}${list.length ? ' linked' : ''}" id="p-${esc(i.num)}">
                            <header>
                                <a class="num mono" href="${D.hashFor(part.id, i.num)}">${esc(i.num)}</a>
                                ${i.page ? `<span class="page">PDF p. ${i.page}</span>` : ''}
                                ${badges(list)}
                            </header>
                            <div class="text">${prose(i.text)}</div>
                            ${linksBlock(list, focus === i.num)}
                        </article>`;
                }).join('') : `<p class="muted">${state.onlyLinked ? 'No paragraph in this chapter is linked to a circular.' : 'No numbered paragraphs were read in this chapter.'}</p>`}
                ${chapter.annexures.length ? `
                    <h3>Annexures</h3>
                    ${chapter.annexures.map(a => `
                        <details class="annexure" id="${esc(a.eId)}">
                            <summary>${esc(a.title.slice(0, 140))}${a.page ? ` <span class="page">PDF p. ${a.page}</span>` : ''}</summary>
                            <div class="text">${prose(a.text)}</div>
                        </details>`).join('')}` : ''}
            </section>`;
        if (focus) {
            const el = document.getElementById(`p-${focus}`);
            if (el) {
                el.classList.add('focus');
                el.scrollIntoView({ block: 'start' });
            }
        } else {
            window.scrollTo({ top: 0 });
        }
    }

    function renderChanges() {
        $('sidebar').hidden = true;
        const rows = D.allChanges(state.links);
        const shortName = Object.fromEntries(state.manifest.parts.map(p => [p.id, p.short]));
        $('content').innerHTML = `
            <div class="part-head">
                <p class="eyebrow">All parts</p>
                <h1>Circulars that amend, supersede or clarify the Manual</h1>
                <p class="muted">${rows.length} links, newest first. Each link was read by one AI tool and checked by another; read the circular before relying on it.</p>
            </div>
            <table class="changes">
                <thead><tr><th>Date</th><th>MAP</th><th>Relation</th><th>Circular</th><th>What changes</th></tr></thead>
                <tbody>${rows.map(({ link, circular }) => {
                    const c = circular || {};
                    const where = link.para
                        ? `<a href="${D.hashFor(link.part, link.para)}">${esc(shortName[link.part] || link.part)} ${esc(link.para)}</a>`
                        : esc(shortName[link.part] || 'MAP (part not named)');
                    const pdf = c.english_pdf_link || c.hindi_pdf_link;
                    return `<tr>
                        <td class="mono">${showDate(c.date_iso, c.date)}</td>
                        <td>${where}</td>
                        <td>${relationPill(link.relation)}</td>
                        <td>${pdf ? `<a href="${esc(pdf)}" target="_blank" rel="noopener noreferrer">${esc(c.subject || c.file)}</a>` : esc(c.subject || c.file)}</td>
                        <td>${esc((link.change || link.note || '').slice(0, 220))}</td>
                    </tr>`;
                }).join('')}</tbody>
            </table>`;
        window.scrollTo({ top: 0 });
    }

    async function renderSearch(query) {
        $('sidebar').hidden = true;
        $('content').innerHTML = '<p class="muted">Searching all parts…</p>';
        const parts = await Promise.all(state.manifest.parts.map(p => loadPart(p.id)));
        const hits = D.search(parts, query, 60);
        $('content').innerHTML = `
            <div class="part-head">
                <p class="eyebrow">Search</p>
                <h1>${hits.length ? `${hits.length}${hits.length === 60 ? '+' : ''} matches` : 'No matches'} for “${esc(query)}”</h1>
                <p class="muted">Every word must appear. The text was read from scans, so try other spellings if a word is missing.</p>
            </div>
            <ol class="hits">${hits.map(h => {
                const target = h.num ? D.hashFor(h.part, h.num) : D.hashFor(h.part, `chapter ${h.chapter}`);
                const list = h.num ? paraLinks(h.part, h.num) : [];
                const clean = String(h.text).replace(/\s+/g, ' ');
                const first = D.normalize(query).split(' ').find(t => clean.toLowerCase().includes(t)) || '';
                const at = Math.max(0, clean.toLowerCase().indexOf(first) - 80);
                return `<li><a href="${target}">
                    <span class="hit-where">${esc(h.short)} ${h.num ? esc(h.num) : 'Annexure'} · Chapter ${h.chapter}: ${esc(h.chapterTitle)}</span>
                    ${badges(list)}
                    <span class="hit-text">${at ? '…' : ''}${esc(clean.slice(at, at + 320))}…</span></a></li>`;
            }).join('')}</ol>`;
        window.scrollTo({ top: 0 });
    }

    // ------------------------------------------------------------ routing

    async function route() {
        try {
            const hash = location.hash.replace(/^#/, '');
            if (hash.startsWith('search/')) {
                const query = decodeURIComponent(hash.slice(7));
                $('mapSearch').value = query;
                renderTabs(null);
                await renderSearch(query);
                return;
            }
            if (hash === 'changes') {
                renderTabs('changes');
                renderChanges();
                return;
            }
            const target = D.parseHash(hash) || { part: state.manifest.parts[0].id, para: null };
            const part = await loadPart(target.part);
            state.part = part.id;
            renderTabs(part.id);
            const para = target.para;
            const chapterNo = para ? Number((/^chapter (\d+)$/i.exec(para) || [])[1] || para.split('.')[0]) : part.chapters[0].n;
            renderChapter(part, chapterNo, para && !/^chapter/i.test(para) ? para : null);
        } catch (error) {
            $('content').innerHTML = `<div class="state"><strong>Could not load the Manual</strong><p>${esc(error.message)}</p></div>`;
        }
    }

    async function start() {
        try {
            state.manifest = await getJson('data/map/manifest.json');
            state.links = await getJson(`data/map/links.json?build=${state.manifest.files['links.json'] || state.manifest.build_id}`);
            // Written by the archive build from the curated histories; the page works without it.
            state.later = await getJson(`data/map/later-changes.json?build=${state.manifest.build_id}`).catch(() => ({}));
            state.byPara = D.indexLinks(state.links);
        } catch (error) {
            $('content').innerHTML = `<div class="state"><strong>Could not load the Manual</strong><p>${esc(error.message)}</p></div>`;
            return;
        }
        $('notice').textContent = state.manifest.notice;
        $('mapStats').innerHTML = `<span><b>${state.manifest.parts.length}</b> parts</span>
            <span><b>${state.manifest.parts.reduce((n, p) => n + p.items, 0).toLocaleString('en-IN')}</b> numbered paragraphs</span>
            <span><b>${state.manifest.links.circulars}</b> circulars linked</span>
            <span><b>${D.allChanges(state.links).length}</b> changes recorded</span>`;
        $('searchForm').addEventListener('submit', event => {
            event.preventDefault();
            const query = $('mapSearch').value.trim();
            if (query) location.hash = `search/${encodeURIComponent(query)}`;
        });
        $('onlyLinked').addEventListener('change', event => {
            state.onlyLinked = event.target.checked;
            if (state.part && state.chapter && !location.hash.startsWith('#search/') && location.hash !== '#changes') {
                renderChapter(state.parts.get(state.part), state.chapter, null);
            }
        });
        window.addEventListener('hashchange', route);
        route();
    }

    start();
})();
