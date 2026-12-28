// Run from _site, with the same scripts and exported page data a reader receives.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {JSDOM} from '../../frontend/node_modules/jsdom/lib/api.js';

const read = path => fs.readFileSync(path, 'utf8');
const key = 'policy/jd/jd-2024-03-26';
const dom = new JSDOM(read('index.html'), {
    url: 'https://example.org/pf-circulars/?doc=' + encodeURIComponent(key),
    runScripts: 'outside-only', pretendToBeVisual: true,
});
const w = dom.window, d = w.document;
const errors = [];
w.alert = message => errors.push(message);
w.HTMLElement.prototype.scrollIntoView = () => {};
w.HTMLDialogElement.prototype.showModal = function () { this.open = true; };
w.fetch = async name => {
    const file = name.split('?')[0];
    const ok = fs.existsSync(file);
    return {ok, json: async () => JSON.parse(read(file))};
};
for (const name of ['pdf-links-data.js', 'pdf-links.js', 'reproduction.js']) w.eval(read(name));
const script = [...d.scripts].find(node => node.textContent.includes('function openOcrModal'));
w.eval(script.textContent);
for (let n = 0; n < 100 && !d.querySelector('#ocrModal').open && !errors.length; n++) {
    await new Promise(resolve => setTimeout(resolve, 10));
}
assert.deepEqual(errors, []);
assert.ok(d.querySelector('#ocrModal').open);
const doc = JSON.parse(read('data/policies/' + key + '.json'));
const content = d.querySelector('#modalOcrText');
assert.equal(content.querySelectorAll('h3').length, doc.pages.length);
assert.equal(content.querySelector('h3').textContent, 'PDF page 1');
assert.equal(d.querySelector('#modalPdfLink').href, w.officialPdf(doc.source_url).href);
// The combined download: one file with the text of every listed circular.
const button = d.querySelector('#downloadCombinedBtn'), year = d.querySelector('#yearFilter');
let combined;
w.confirm = () => true;
w.URL.createObjectURL = blob => { combined = blob; return 'blob:test'; };
w.URL.revokeObjectURL = () => {};
w.HTMLAnchorElement.prototype.click = () => {};
const until = async test => {
    for (let n = 0; n < 2000 && !test(); n++) await new Promise(resolve => setTimeout(resolve, 10));
    assert.ok(test(), String(test));
};
await until(() => { year.value = '2009-2010'; return year.value === '2009-2010'; });
year.dispatchEvent(new w.Event('change', {bubbles: true}));
await until(() => !button.disabled);
button.click();
await until(() => combined || errors.length);
assert.deepEqual(errors, []);
const saved = await new Promise(resolve => {
    const reader = new w.FileReader();
    reader.onload = () => resolve(reader.result);
    reader.readAsText(combined);
});
assert.match(saved, /COMBINED REPRODUCED CIRCULARS/);
const count = Number(saved.match(/Circulars: +(\d+)/)[1]);
assert.ok(count > 0 && saved.includes(`[${count}/${count}]`));
const {format, find} = w.Reproduction;
const text = '  दिनांक 01/04/2026    15,000\r\n\r\n\r\nDo not deduct.';
const result = format({pages: ['', text], total_pages: '9', pages_indexed: '2'});
assert.equal(result.text, 'PDF page 2\n\n  दिनांक 01/04/2026    15,000\n\nDo not deduct.');
assert.match(result.coverage, /2 of 9/);
assert.match(result.coverage, /Partial reproduction/);
const gap = format({pages: [{page_number: null, text: 'Opening'}, {page_number: 7, text: 'Later'}],
    total_pages: 7, pages_indexed: 6});
assert.match(gap.text, /page boundaries unavailable/);
assert.ok(!gap.text.includes('page null'));
assert.equal(gap.sections[1].label, 'PDF page 7');
const partial = JSON.parse(read('data/search/incomplete.json'));
assert.ok(partial.every(row => row.pages_indexed < row.total_pages));
assert.equal(JSON.parse(read('data/search/catalog.json')).documents.filter(row => row[13]).length, partial.length);
assert.ok(!format({compiled_copy: true, pages: [text]}).text.includes('PDF page'));
assert.equal(format({ocr_content: 'Document only'}).text, 'Document only');
const rows = ['one', 'two'].map(year => {
    const url = 'https://example.org/' + year + '/161.pdf';
    return {_fy: year, english_pdf_link: url, _ocr_link: url};
});
assert.equal(find(rows, '161.pdf'), null);
assert.equal(find(rows, '161.pdf', 'two'), rows[1]);
assert.equal(find(rows, rows[0].english_pdf_link), rows[0]);
const links = JSON.parse(read('data/search/reading-links.json'));
const fallback = JSON.parse(read('data/policies/jd.json')).documents.find(doc => !doc.has_page_text && doc.reading_key);
assert.equal(links[fallback.source_url], fallback.reading_key);
await w.openDocFromQuery(fallback.reading_key);
assert.ok(content.textContent.trim());
assert.equal(d.querySelector('#modalPdfLink').href, w.officialPdf(fallback.source_url).href);
assert.deepEqual(errors, []);
dom.window.close();
console.log('Reproduced policy pages, archive fallback and document identity passed.');
