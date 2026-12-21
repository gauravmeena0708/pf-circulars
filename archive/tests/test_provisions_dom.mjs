// Run from _site after scripts.build_archive: node ../archive/tests/test_provisions_dom.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {JSDOM} from '../../frontend/node_modules/jsdom/lib/api.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const data = JSON.parse(fs.readFileSync('data/provisions.json', 'utf8'));
const html = fs.readFileSync('explore.html', 'utf8').replace(/<script[\s\S]*?<\/script>/g, '');
const dom = new JSDOM(html, {url:'https://example.org/pf-circulars/explore.html#provisions', runScripts:'outside-only', pretendToBeVisual:true});
const w = dom.window, d = w.document;
w.fetch = async name => ({ok:true, json:async () => JSON.parse(fs.readFileSync(path.join(process.cwd(), name), 'utf8'))});
for (const file of ['pdf-links-data.js', 'pdf-links.js']) w.eval(fs.readFileSync(file, 'utf8'));
w.eval(fs.readFileSync(path.join(here, '..', 'provisions.js'), 'utf8'));
async function until(test) {
  for (let i = 0; i < 100; i++) { if (test()) return; await new Promise(r => setTimeout(r, 10)); }
  throw new Error('UI condition was not reached');
}
const P = w.ProvisionLookup;
// The search box understands the usual ways of writing a provision.
assert.deepEqual({...P.parse('para 68L')}, {kind:'para', number:'68L', words:''});
assert.deepEqual({...P.parse('u/s 14B')}, {kind:'section', number:'14B', words:''});
assert.deepEqual({...P.parse('14-B')}, {kind:'', number:'14B', words:''});
assert.equal(P.parse('pension').words, 'pension');

// Data: every citation points at a circular, keeps a snippet with the cited words, and is in issue order.
assert.ok(data.provisions.length > 100);
for (const p of data.provisions) {
  const dates = p.citations.map(c => data.circulars[c.c].date || '');
  assert.deepEqual(dates, [...dates].sort(), p.id + ' is in issue order');
  for (const c of p.citations) assert.ok(c.snippet[1].includes(p.number.replace(/[A-Z]+$/, '')), p.id + ' snippet');
}

const panel = d.getElementById('panelProvisions');
P.render(panel, 'epf_scheme:68l');  // the address is lower case; the id is found regardless
await until(() => panel.querySelector('.prov-head h2'));
assert.equal(panel.querySelector('.prov-head h2').textContent, 'Para 68L');
const p68 = data.provisions.find(p => p.id === 'epf_scheme:68L');
assert.equal(panel.querySelectorAll('.prov-cite').length, p68.citations.length);
assert.ok(panel.querySelector('.prov-note').textContent.startsWith('Citing a provision is not changing it'));
assert.ok(panel.querySelector('.prov-cite mark').textContent.includes('68L'));
// Retired-site links open the current EPFO file or the archived copy, never the dead address.
for (const a of panel.querySelectorAll('.prov-cite-foot a[target=_blank]')) assert.ok(!a.href.includes('/site_docs/') || a.href.startsWith('https://web.archive.org/'));
assert.ok(panel.querySelector('[data-provision="epf_scheme:68L"]').getAttribute('aria-pressed') === 'true');

// Newest first reverses the list.
const first = panel.querySelector('.prov-cite time').getAttribute('datetime');
const order = panel.querySelector('#provOrder');
order.value = 'newest'; order.dispatchEvent(new w.Event('change', {bubbles:true}));
const times = [...panel.querySelectorAll('.prov-cite time')].map(t => t.getAttribute('datetime'));
assert.equal(times.at(-1), first);

// Typing a number with one match opens it and records it in the address.
const search = panel.querySelector('#provSearch');
search.value = 'section 14B'; search.dispatchEvent(new w.Event('input', {bubbles:true}));
assert.equal(panel.querySelector('.prov-head h2').textContent, 'Section 14B');
assert.equal(w.location.hash, '#provisions/epf_act:14b');
// The rail lists only matching provisions; an unknown number says so.
search.value = '999'; search.dispatchEvent(new w.Event('input', {bubbles:true}));
assert.ok(panel.querySelector('.prov-empty'));
// Filtering by instrument keeps only that group.
search.value = ''; search.dispatchEvent(new w.Event('input', {bubbles:true}));
const pick = panel.querySelector('#provInstrument');
pick.value = 'eps'; pick.dispatchEvent(new w.Event('change', {bubbles:true}));
assert.deepEqual([...panel.querySelectorAll('.prov-group h3')].map(h => h.firstChild.textContent), ['Employees’ Pension Scheme, 1995']);
// Curated circulars link to their history by its Pages id, with its name.
const history = [...d.querySelectorAll('.prov-history')][0];
if (history) assert.ok(/^policies\.html#[a-z0-9_]+$/.test(history.getAttribute('href')) && !history.textContent.includes('_'));
console.log('Provision lookup: parsing, data order, deep link, ordering, search, filters and links passed.');
