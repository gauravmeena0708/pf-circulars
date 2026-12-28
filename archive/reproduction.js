// Preserve wording, digits, line breaks and column spacing. Never infer page numbers from whitespace.
window.Reproduction = (() => {
    function clean(text) {
        return String(text || '').replace(/\r\n?/g, '\n').replace(/\f/g, '\n\n')
            .replace(/[\x00-\x08\x0b\x0e-\x1f]/g, '').replace(/[ \t]+$/gm, '')
            .replace(/\n{3,}/g, '\n\n').replace(/^\n+|\n+$/g, '');
    }

    function format(record) {
        const compiled = record.compiled_copy;
        const sections = (record.pages || []).map((page, i) => {
            const text = clean(typeof page === 'string' ? page : page.text);
            const number = typeof page === 'string' ? i + 1 : page.page_number;
            const label = Number.isInteger(number) && number > 0 ? 'PDF page ' + number : 'Opening text · page boundaries unavailable';
            return {label: compiled ? 'Compilation excerpt ' + (i + 1) : label, text};
        }).filter(section => section.text.trim());
        if (!sections.length) sections.push({label: '', text: clean(record.ocr_content)});
        const indexed = Number(record.pages_indexed);
        const total = Number(record.total_pages);
        let coverage = 'Available text only. Some pages or passages may be missing.';
        if (compiled) coverage = 'From a compilation. Original page numbers are unavailable.';
        else if (indexed > 0 && total >= indexed) {
            coverage = (indexed < total ? 'Partial reproduction. ' : '') + indexed + ' of ' + total + ' pages indexed.';
        }
        return {sections, coverage, text: sections.map(s => (s.label ? s.label + '\n\n' : '') + s.text).join('\n\n')};
    }

    function find(rows, key, year) {
        const exact = rows.find(row => row._ocr_link === key);
        if (exact) return exact;
        // Old bookmarks used just the file name. Do not guess across reused upload names.
        const matches = rows.filter(row => (!year || row._fy === year) &&
            [row.english_pdf_link, row.hindi_pdf_link].some(url => url && (url === key || url.endsWith('/' + key))));
        return matches.length === 1 ? matches[0] : null;
    }
    return {format, find};
})();
