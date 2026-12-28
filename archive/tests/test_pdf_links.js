// Run from _site: node ../archive/tests/test_pdf_links.js
const assert = require('assert');
const fs = require('fs');
const vm = require('vm');

const context = { window: {} };
context.window.PDF_LINKS = {
    old_prefix: 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/',
    new_prefix: 'https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/',
    links: { 'Y2024-2025/WSU_CircularCovid-19_advance-discontinue.pdf': '2025/09/WSU_CircularCovid-19_advance-discontinue.pdf',
        'Y2016-2017/B.pdf': 'https://pmvbry.epfindia.gov.in/wp-content/uploads/2025/09/B-1.pdf' },
};
vm.runInNewContext(fs.readFileSync('pdf-links.js', 'utf8'), context);
const officialPdf = context.window.officialPdf;

const moved = officialPdf('https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2024-2025/WSU_CircularCovid-19_advance-discontinue.pdf');
assert.strictEqual(moved.href, 'https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/2025/09/WSU_CircularCovid-19_advance-discontinue.pdf');
assert.strictEqual(moved.kind, 'current');

// The same old path written with the epfo.gov.in host resolves too.
assert.strictEqual(officialPdf('https://www.epfo.gov.in/site_docs/PDFs/Circulars/Y2024-2025/WSU_CircularCovid-19_advance-discontinue.pdf').href, moved.href);

// A file that only the site's own host serves is recorded with its full address.
assert.strictEqual(officialPdf('https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2016-2017/B.pdf').href,
    'https://pmvbry.epfindia.gov.in/wp-content/uploads/2025/09/B-1.pdf');

const old = officialPdf('https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2009-2010/DEO_13.pdf');
assert.strictEqual(old.kind, 'archived');
assert.strictEqual(old.href, 'https://web.archive.org/web/https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2009-2010/DEO_13.pdf');

const current = 'https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/2026/12/x.pdf';
assert.strictEqual(officialPdf(current).href, current);
assert.strictEqual(officialPdf('').href, '');

assert.ok(fs.readFileSync('pdf-links-data.js', 'utf8').startsWith('// Generated'));
for (const page of ['index.html', 'explore.html', 'map.html']) {
    const html = fs.readFileSync(page, 'utf8');
    assert.ok(html.indexOf('pdf-links-data.js') < html.indexOf('pdf-links.js"'), page);
}
console.log('PDF link resolution passed.');
