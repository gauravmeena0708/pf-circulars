import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {JSDOM} from '../../frontend/node_modules/jsdom/lib/api.js';

const html = fs.readFileSync('policies.html', 'utf8');
const expected = JSON.parse(fs.readFileSync('data/policies/index.json','utf8')).policies.length;
const dom = new JSDOM(html,{url:'https://example.org/pf-circulars/policies.html#jd',runScripts:'outside-only',pretendToBeVisual:true});
const w = dom.window, d = w.document;
let copied = '';
w.HTMLElement.prototype.scrollIntoView = () => {};
Object.defineProperty(w.navigator,'clipboard',{value:{writeText:async text => {copied=text;}}});
w.fetch = async name => {
  const json = JSON.parse(fs.readFileSync(path.join(process.cwd(),name),'utf8'));
  if (name.endsWith('/jd.json')) {
    w.PDF_LINKS.links['test/mapped.pdf'] = '2025/09/replacement.pdf';
    for (const [id,file] of [['jd-2024-03-26','mapped'],['jd-2024-07-31','missing']]) {
      const doc = json.documents.find(item => item.id === id);
      doc.source_url = w.PDF_LINKS.old_prefix + 'test/' + file + '.pdf';
    }
  }
  if (name.endsWith('/employee_benefits.json')) json.documents[0].notes = ['<img src=x onerror=alert(1)>'];
  return {ok:true,json:async () => json};
};
w.matchMedia = () => ({matches:false});
for (const script of d.querySelectorAll('script[src]')) w.eval(fs.readFileSync(script.getAttribute('src'),'utf8'));
async function until(test) {
  for (let i=0;i<100;i++) {
    if (test()) return;
    await new Promise(resolve => setTimeout(resolve,10));
  }
  throw new Error('UI condition was not reached');
}
const title = () => d.querySelector('#policy-detail h2')?.textContent || '';
const change = (id,value,event='input') => {d.getElementById(id).value=value;d.getElementById(id).dispatchEvent(new w.Event(event,{bubbles:true}));};
await until(() => title().includes('JD'));
const reading = d.querySelector('#doc-jd-2024-03-26 .source-actions a:nth-of-type(2)');
assert.equal(new URL(reading.href).searchParams.get('doc'), 'policy/jd/jd-2024-03-26');
assert.equal(d.querySelectorAll('.policy-card').length,expected);
assert.ok(d.querySelector('#doc-jd-2024-03-26').textContent.includes('Version 2.0'));
assert.ok(d.querySelector('#doc-jd-2024-07-31').textContent.includes('Version 3.0'));
assert.match(d.querySelector('#doc-jd-2024-03-26 .source-link').href,
  /^https:\/\/pmvbry-cdn\.epfindia\.gov\.in\/wp-content\/uploads\/2025\/09\/replacement\.pdf#page=1$/);
const fallback = d.querySelector('#doc-jd-2024-07-31 .source-link');
assert.ok(fallback.href.startsWith('https://web.archive.org/web/' + w.PDF_LINKS.old_prefix));
assert.ok(fallback.textContent.includes('Internet Archive'));
// The chain diagram: one lane for the JD collection, stops as buttons that open their entry.
const stops = [...d.querySelectorAll('.lane .stop')];
assert.ok(stops.length >= 5 && d.querySelector('.chains-head').textContent.includes('not that the instruction is in force'));
assert.ok(!d.querySelector('.chains').textContent.includes('latest word'));
assert.ok(d.querySelector('.chain-text').textContent.includes('quote checked'));
stops[0].click();
assert.ok(d.getElementById('doc-' + stops[0].dataset.goto).classList.contains('flash'));
// An earlier circular's own entry says which later circular changes it and what it changes, and jumps there.
const later = d.querySelector('.changed-later');
assert.ok(later, 'an earlier JD circular shows its later change');
assert.ok(later.querySelector('.change p').textContent.length > 20);
const changedStop = stops.find(s => s.title);
assert.ok(changedStop && /^This circular was (partly changed|superseded) by /.test(changedStop.title));
assert.ok(changedStop.getAttribute('aria-label').includes(changedStop.title));
const jump = later.querySelector('.goto');
jump.click();
assert.ok(d.getElementById('doc-' + jump.dataset.goto).classList.contains('flash'));
assert.ok(d.querySelector('.lane .arc title').textContent.length > 5);
d.querySelector('[data-policy="employee_benefits"]').click();
await until(() => title().includes('employee benefits'));
assert.ok(d.querySelector('#policy-detail').textContent.includes('Original page text missing'));
assert.ok(d.querySelector('#policy-detail').textContent.includes('<img src=x onerror=alert(1)>'));
assert.equal(d.querySelector('#policy-detail img'),null);
change('query','10C');
await until(() => title().includes('Form 10C'));
change('as-of','2026-09-17','change');
await until(() => !d.querySelector('#doc-eps-amend-2026-09-25') && d.querySelector('#doc-eps-scheme-2026-06-29'));
change('as-of','2026-09-25','change');
await until(() => d.querySelector('#doc-eps-amend-2026-09-25'));
change('history-order','oldest','change');
const times = [...d.querySelectorAll('.entry time')].map(n => n.getAttribute('datetime'));
assert.deepEqual(times,[...times].sort());
d.querySelector('[data-document="eps-amend-2026-09-25"]').click();
await until(() => copied.endsWith('#eps_withdrawal/eps-amend-2026-09-25'));
assert.ok(copied.includes('as_of=2026-09-25'));
change('query','this-source-does-not-exist');
await until(() => d.querySelector('#policy-detail').textContent.includes('No matching policy'));
d.getElementById('filters').reset();
await until(() => d.querySelectorAll('.policy-card').length===expected && title());
change('mobile-policy','edli_benefits','change');
await until(() => title().includes('EDLI'));
assert.equal(d.querySelector('[data-policy="edli_benefits"]').getAttribute('aria-pressed'),'true');

d.querySelector('[data-view="sops"]').click();
await until(()=>d.getElementById('page-title').textContent==='SOPs & procedures');
assert.ok(!d.querySelector('[data-policy="dearness"]'));
assert.equal(d.getElementById('sop-gaps').hidden,false);
change('query','inoperative');
await until(()=>title().includes('Inoperative'));
assert.ok(d.getElementById('policy-detail').textContent.includes('Version 2.0'));
change('as-of','2024-08-01','change');
await until(()=>!d.querySelector('#doc-inoperative-2024-08-02'));
assert.ok(d.querySelector('#doc-inoperative-2024-02-07'));
assert.ok(w.location.search.includes('view=sops'));
change('query','EPFiGMS');
await until(()=>d.getElementById('policy-detail').textContent.includes('No matching'));
assert.ok(d.querySelector('#sop-gaps details').open);
assert.ok(d.getElementById('sop-gaps').textContent.includes('user manual'));
dom.window.close();
console.log('Policy UI navigation, versions, dates, copy links, empty states and safe rendering passed.');
