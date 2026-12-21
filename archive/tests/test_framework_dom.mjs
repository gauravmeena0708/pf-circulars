// Run from _site after scripts.build_archive: node ../archive/tests/test_framework_dom.mjs
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {JSDOM} from '../../frontend/node_modules/jsdom/lib/api.js';

const html = fs.readFileSync('framework.html', 'utf8').replace(/<script[\s\S]*?<\/script>/g, '');
async function page(counts) {
  const dom = new JSDOM(html, {url:'https://example.org/pf-circulars/framework.html', runScripts:'outside-only'});
  const w = dom.window;
  w.fetch = async () => ({ok:true, json:async () => ({schema_version:1, counts})});
  w.eval(fs.readFileSync('framework.js', 'utf8'));
  await w.FrameworkPage.init();
  return w.document;
}
// Nine layers, from the Constitution to circulars, each reachable from the strip.
let d = await page(JSON.parse(fs.readFileSync('data/framework.json', 'utf8')).counts);
const layers = [...d.querySelectorAll('.layer')].map(l => l.id);
assert.deepEqual(layers, ['preamble', 'directives', 'competence', 'landscape', 'law', 'schemes', 'amendments', 'manuals', 'circulars']);
assert.deepEqual([...d.querySelectorAll('.strip a')].map(a => a.getAttribute('href').slice(1)), layers);
assert.ok(d.querySelector('.pf-disclaimer').textContent.includes('not legal advice'));
assert.ok(d.querySelector('.pf-disclaimer').textContent.includes('may be incomplete'));
assert.match(d.querySelector('#circulars [data-count="circulars"]').textContent, /^\d[\d,]*$/);

// Every link shown points at a page the site has; links to views not built yet are hidden.
for (const a of d.querySelectorAll('.in-archive a:not([hidden])')) assert.ok(fs.existsSync(a.getAttribute('href').split(/[?#]/)[0]), a.getAttribute('href'));
// A view whose data is missing is hidden, never shown with an empty number.
d = await page({circulars: 10});
assert.equal(d.querySelector('a[data-needs="provisions"]').hidden, true);
assert.equal(d.querySelector('[data-count="manual_parts"]').closest('a').hidden, true);
assert.equal(d.querySelector('[data-count="circulars"]').closest('a').hidden, false);
console.log('Framework page: layers, strip, notice, counts, links and missing data passed.');
