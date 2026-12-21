// Provision lookup for the Policy hub: every circular that cites a section of the EPF Act or the Code, or a
// paragraph of the EPF, Pension or EDLI Scheme, in issue order, with the cited line and its PDF page.
// Data: data/provisions.json, written by scripts/build_provision_index.py. Citing a provision is not changing it;
// change status is shown only where a curated history records it.
'use strict';
(function () {
    const state = { data: null, loading: null, selected: '', query: '', instrument: '', order: 'oldest' };
    const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
    const QUICK = ['epf_scheme:68L', 'epf_scheme:26A', 'epf_act:7A', 'epf_act:14B', 'epf_act:7Q', 'epf_act:17', 'epf_scheme:27A', 'epf_act:6A'];

    function el(tag, attrs = {}, ...children) {
        const node = document.createElement(tag);
        Object.entries(attrs).forEach(([k, v]) => { if (v != null && v !== false) node.setAttribute(k, String(v)); });
        children.flat(Infinity).filter(c => c != null && c !== false).forEach(c => node.append(c));
        return node;
    }
    const dateText = iso => {
        if (!iso) return 'Date not recorded';
        const [y, m, d] = iso.split('-');
        return (+d) + ' ' + MONTHS[+m - 1] + ' ' + y;
    };
    const instrumentLabel = id => (state.data.instruments.find(i => i.id === id) || {}).label || id;
    const kindWord = p => p.kind === 'section' ? 'Section' : 'Para';
    const name = p => kindWord(p) + ' ' + p.number;

    // "68L", "para 26A", "section 7A", "u/s 14B", "s. 7Q" or a word such as "pension": {kind, number, words}.
    function parse(query) {
        const q = (query || '').trim();
        const m = q.match(/^(?:(para(?:graph)?|section|sec\.?|s\.|u\/s)\s*)?(\d{1,3})\s*-?\s*([a-z]{0,2})\b/i);
        if (!m) return { kind: '', number: '', words: q.toLowerCase() };
        const word = (m[1] || '').toLowerCase();
        const kind = word.startsWith('para') ? 'para' : word ? 'section' : '';
        return { kind, number: (m[2] + m[3]).toUpperCase(), words: q.slice(m[0].length).trim().toLowerCase() };
    }

    function matches(p, wanted) {
        if (state.instrument && p.instrument !== state.instrument) return false;
        if (wanted.kind && p.kind !== wanted.kind) return false;
        if (wanted.number) return p.number === wanted.number || (wanted.number.length >= 2 && p.number.startsWith(wanted.number) && /[A-Z]/.test(p.number.slice(wanted.number.length)));
        if (wanted.words) return instrumentLabel(p.instrument).toLowerCase().includes(wanted.words);
        return true;
    }

    function rail() {
        const wanted = parse(state.query);
        const groups = state.data.instruments.map(instrument => ({
            instrument,
            items: state.data.provisions.filter(p => p.instrument === instrument.id && matches(p, wanted)),
        })).filter(g => g.items.length);
        if (!groups.length) return el('p', { class: 'prov-empty' }, 'No cited provision matches. Try a number such as 68L or 7A.');
        return groups.map(g => el('div', { class: 'prov-group' },
            el('h3', {}, g.instrument.label, el('span', {}, g.items.length)),
            el('ul', {}, g.items.map(p => el('li', {},
                el('button', { type: 'button', class: 'prov-item', 'data-provision': p.id, 'aria-pressed': p.id === state.selected ? 'true' : 'false' },
                    el('span', {}, name(p)),
                    el('span', { class: 'prov-count', 'aria-label': p.citations.length + ' circulars' }, p.citations.length)))))));
    }

    function citation(c, provision) {
        const circular = state.data.circulars[c.c];
        const pdf = window.officialPdf ? window.officialPdf(circular.link) : { href: circular.link, kind: 'current' };
        const href = pdf.href ? pdf.href + (c.page && pdf.kind === 'current' ? '#page=' + c.page : '') : null;
        const [before, cited, after] = c.snippet;
        return el('li', { class: 'prov-cite' },
            el('div', { class: 'prov-cite-meta' },
                el('time', { datetime: circular.date || '' }, dateText(circular.date)),
                circular.number ? el('span', {}, circular.number) : null,
                circular.division ? el('span', {}, circular.division) : null),
            el('div', { class: 'prov-cite-title' }, circular.title || 'Untitled circular'),
            el('blockquote', {}, before + ' ', el('mark', {}, cited), ' ' + after),
            el('div', { class: 'prov-cite-foot' },
                c.page ? el('span', {}, 'PDF page ' + c.page) : el('span', { class: 'prov-muted' }, 'Page not recorded'),
                c.clauses.length ? el('span', {}, 'Cites ' + c.clauses.map(x => provision.number + x).join(', ')) : null,
                c.inferred ? el('span', { class: 'prov-flag', title: 'The circular says "the Act" or "the Scheme"; the instrument was read from the rest of the passage.' }, 'Instrument inferred') : null,
                circular.collections.map(id => el('a', { class: 'prov-history', href: 'policies.html#' + encodeURIComponent(id) }, 'Curated history: ' + ((state.data.collections || {})[id] || id))),
                href ? el('a', { href, target: '_blank', rel: 'noopener noreferrer' }, pdf.kind === 'archived' ? 'Archived PDF ↗' : 'Open PDF ↗') : null));
    }

    function detail() {
        const p = state.data.provisions.find(x => x.id === state.selected);
        if (!p) {
            return el('div', { class: 'prov-intro' },
                el('h2', {}, 'Look up a provision'),
                el('p', {}, 'Type a section of the EPF Act or the Code, or a paragraph of the EPF, Pension or EDLI Scheme, to see every circular that cites it, in issue order, with the line that cites it.'),
                el('div', { class: 'prov-quick' }, QUICK.map(id => state.data.provisions.find(x => x.id === id)).filter(Boolean).map(x =>
                    el('button', { type: 'button', class: 'prov-chip', 'data-provision': x.id }, name(x) + ' · ' + instrumentLabel(x.instrument).replace(/,.*$/, '')))));
        }
        const cites = [...p.citations];
        if (state.order === 'newest') cites.reverse();
        const curated = new Set(p.citations.filter(c => state.data.circulars[c.c].collections.length).map(c => c.c)).size;
        return el('div', {},
            el('div', { class: 'prov-head' },
                el('div', {},
                    el('p', { class: 'prov-eyebrow' }, instrumentLabel(p.instrument)),
                    el('h2', {}, name(p)),
                    el('p', { class: 'prov-stats' }, p.citations.length + ' circular' + (p.citations.length === 1 ? '' : 's') + ' cite it'
                        + (curated ? ' · ' + curated + ' in curated histories' : ''))),
                el('label', { class: 'prov-order' }, 'Order ',
                    el('select', { id: 'provOrder' },
                        el('option', { value: 'oldest', selected: state.order === 'oldest' ? '' : null }, 'Oldest first'),
                        el('option', { value: 'newest', selected: state.order === 'newest' ? '' : null }, 'Newest first')))),
            el('p', { class: 'prov-note' }, 'Citing a provision is not changing it, and a later circular does not replace an earlier one unless it says so. Checked changes are recorded only in the curated histories.'),
            el('ol', { class: 'prov-list' }, cites.map(c => citation(c, p))));
    }

    function render(panel, arg) {
        if (!state.data) {
            panel.querySelector('#provDetail').textContent = 'Loading cited provisions…';
            state.loading = state.loading || fetch('data/provisions.json').then(r => {
                if (!r.ok) throw new Error('HTTP ' + r.status);
                return r.json();
            }).then(d => { state.data = d; }).catch(err => {
                panel.querySelector('#provDetail').textContent = 'The provision index could not be loaded (' + err.message + ').';
                throw err;
            });
            state.loading.then(() => render(panel, arg), () => {});
            return;
        }
        if (arg !== undefined) {
            const id = (arg || '').toLowerCase();
            const found = state.data.provisions.find(p => p.id.toLowerCase() === id);
            state.selected = found ? found.id : '';
        }
        panel.querySelector('#provRail').replaceChildren(...[rail()].flat());
        panel.querySelector('#provDetail').replaceChildren(detail());
        const total = state.data.provisions.reduce((n, p) => n + p.citations.length, 0);
        panel.querySelector('#provCoverage').textContent = state.data.provisions.length + ' provisions, ' + total.toLocaleString('en-IN')
            + ' citations in ' + state.data.circulars.length.toLocaleString('en-IN') + ' circulars. Read from the circulars’ text: a citation counts only where the instrument is named next to the number, or the number is one only the EPF law uses.';
        bind(panel);
    }

    function select(panel, id) {
        state.selected = id;
        const hash = '#provisions/' + id.toLowerCase();
        if (location.hash.toLowerCase() !== hash) history.replaceState(null, '', hash);
        render(panel);
        panel.querySelector('#provDetail').focus({ preventScroll: true });
    }

    function bind(panel) {
        if (panel.dataset.bound) return;
        panel.dataset.bound = '1';
        const search = panel.querySelector('#provSearch');
        search.addEventListener('input', () => {
            state.query = search.value;
            const wanted = parse(search.value);
            panel.querySelector('#provRail').replaceChildren(...[rail()].flat());
            // An exact number with one match opens it straight away.
            const exact = wanted.number && state.data.provisions.filter(p => p.number === wanted.number && matches(p, wanted));
            if (exact && exact.length === 1) select(panel, exact[0].id);
        });
        panel.querySelector('#provInstrument').addEventListener('change', e => { state.instrument = e.target.value; render(panel); });
        panel.addEventListener('click', e => {
            const pick = e.target.closest('[data-provision]');
            if (pick) select(panel, pick.dataset.provision);
        });
        panel.addEventListener('change', e => {
            if (e.target.id === 'provOrder') { state.order = e.target.value; render(panel); }
        });
        const select_ = panel.querySelector('#provInstrument');
        state.data.instruments.filter(i => state.data.provisions.some(p => p.instrument === i.id))
            .forEach(i => select_.append(el('option', { value: i.id }, i.label)));
    }

    window.ProvisionLookup = { render, parse };
})();
