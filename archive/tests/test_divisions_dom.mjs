// Run from _site after scripts.build_archive: node ../archive/tests/test_divisions_dom.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {JSDOM} from '../../frontend/node_modules/jsdom/lib/api.js';

const here = path.dirname(fileURLToPath(import.meta.url));
const data = JSON.parse(fs.readFileSync('data/divisions.json', 'utf8'));
const dom = new JSDOM(fs.readFileSync('divisions.html', 'utf8'), {url:'https://example.org/pf-circulars/divisions.html', runScripts:'outside-only', pretendToBeVisual:true});
const w = dom.window, d = w.document;
w.HTMLElement.prototype.scrollIntoView = () => {};
w.matchMedia = () => ({matches:false});
w.fetch = async name => ({ok:true, json:async () => JSON.parse(fs.readFileSync(path.join(process.cwd(), name), 'utf8'))});
w.eval(fs.readFileSync(path.join(here, '..', 'divisions.js'), 'utf8'));
async function until(test) {
  for (let i = 0; i < 100; i++) { if (test()) return; await new Promise(r => setTimeout(r, 10)); }
  throw new Error('UI condition was not reached');
}
const R = w.DivisionRegister;
// Dates keep their precision; a bare year counts from its end, so age is never overstated.
assert.equal(R.show({date:'2025-12-11', precision:'day'}), '11 Dec 2025');
assert.equal(R.show({date:'2019-01', precision:'month'}), 'Jan 2019');
assert.equal(R.show({date:'2019', precision:'year'}), '2019');
const today = new Date(2026, 11, 21);
assert.ok(Math.abs(R.age({date:'2016', precision:'year'}, today) - 9.97) < 0.02);
assert.equal(R.band({status_kind:'ended'}, 30), 'ended');
assert.equal(R.band({status_kind:'active'}, 12), 'old');

await until(() => d.querySelectorAll('#rows .item').length);
assert.equal(d.querySelectorAll('#divisions tbody tr').length, data.divisions.length);
const rules = data.rows.filter(r => r.nature === 'rule');
// Standing rules by default, longest since the latest circular first, ended ones last.
let items = [...d.querySelectorAll('#rows .item')];
assert.equal(items.length, rules.length);
assert.ok(!items[0].classList.contains('is-ended'));
assert.ok(items.at(-1).classList.contains('is-ended') || !rules.some(r => r.status_kind === 'ended'));
assert.ok(d.getElementById('stats').textContent.includes('with no circular for 10+ years'));
// Ended policies are never counted as overdue.
d.querySelectorAll('#rows .item.is-ended').forEach(i => assert.equal(i.querySelector('.age-text').textContent, 'Not counted'));
// Expanding a row shows its circulars and the division inventory link.
items[0].querySelector('.expand').click();
const detail = d.getElementById(items[0].querySelector('.expand').getAttribute('aria-controls'));
assert.equal(detail.hidden, false);
assert.ok(detail.querySelector('dl').textContent.length > 10);
// Picking a division in the overview filters the register and records it in the address.
const first = data.divisions[0];
d.querySelector(`[data-division="${first.id}"]`).click();
items = [...d.querySelectorAll('#rows .item')];
assert.equal(items.length, rules.filter(r => r.division === first.id).length);
assert.ok(w.location.search.includes('division=' + first.id));
assert.ok(d.getElementById('shown').textContent.includes(first.name));
// All kinds, a search and the empty state.
const set = (id, value) => { d.getElementById(id).value = value; d.getElementById(id).dispatchEvent(new w.Event('change', {bubbles:true})); };
set('division', '');
set('kind', '');
assert.equal(d.querySelectorAll('#rows .item').length, data.rows.length);
set('query', 'no-such-policy-anywhere');
assert.equal(d.getElementById('empty').hidden, false);
// Links to curated histories use the Pages policy id.
set('query', '');
const history = d.querySelector('#rows .links-cell a');
assert.ok(history && /^policies\.html#[a-z0-9_]+$/.test(history.getAttribute('href')));
assert.ok(d.querySelector('.pf-disclaimer').textContent.includes('may be incomplete'));
console.log('Division register: dates, ordering, filters, expansion and links passed.');
