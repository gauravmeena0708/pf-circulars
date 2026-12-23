const assert = require('node:assert/strict');
const fs = require('node:fs');
const D = require('../policies-data.js');
const read = name => JSON.parse(fs.readFileSync('data/policies/' + name + '.json', 'utf8'));
const index = read('index');
assert.ok(index.policies.length >= 34);
for (const p of index.policies) {
  const detail = read(p.id);
  assert.equal(p.documents.length, detail.documents.length);
  assert.equal(new Set(detail.documents.map(d => d.id)).size, detail.documents.length);
  assert.ok(detail.documents.every(d => /^\d{4}-\d{2}-\d{2}$/.test(d.issued_on)));
  for (const doc of detail.documents) {
    assert.ok(!('local_pdf' in doc) && !('source_file' in doc) && !('pages' in doc));
    assert.ok(doc.evidence_pages.every(n => Number.isInteger(n) && n > 0));
  }
}
const eps = read('eps_withdrawal');
assert.ok(!D.documentsAsOf(eps, '2026-09-17').some(d => d.id === 'eps-amend-2026-09-25'));
assert.ok(D.documentsAsOf(eps, '2026-09-25').some(d => d.id === 'eps-amend-2026-09-25'));
assert.ok(!D.visibleRelationships(eps, '2026-09-17').some(r => r.source === 'eps-amend-2026-09-25'));
const edition = eps.documents.find(d => d.id === 'eps-amend-2026-09-25');
assert.equal(edition.effective_from, '2026-09-17');
assert.equal(D.versionLabel(edition), '');
assert.equal(D.versionLabel({title:'Joint Declaration SOP version 2.0'}), 'Version 2.0');
assert.equal(D.versionLabel({title:'Circular dated 2026',version_label:'2026-06-29'}), '');
assert.ok(D.filterPolicies(index.policies,'10C').some(p => p.id === 'eps_withdrawal'));
assert.equal(D.filterPolicies(index.policies,'10C')[0].id,'eps_withdrawal');
assert.ok(D.filterPolicies(index.policies,'10C').some(p => p.id === 'closed_establishments'));
assert.ok(D.filterPolicies(index.policies,'G.S.R. 715').some(p => p.id === 'edli_benefits'));
assert.ok(!D.filterPolicies(index.policies,'G.S.R. 715','2024-11-17').some(p => p.id === 'edli_benefits'));
assert.equal(D.safeUrl('javascript:alert(1)'), '');
assert.equal(D.safeUrl('file:///C:/private.pdf'), '');
assert.equal(D.safeUrl('https://secret@example.org/a'), '');
const source = {source_url:'https://example.gov/a.pdf',evidence_pages:[2]};
assert.equal(D.sourcePage(source, 2), 'https://example.gov/a.pdf#page=2');
assert.equal(D.sourcePage(source, 9), 'https://example.gov/a.pdf');
assert.equal(D.sourcePage({...source,compiled_copy:true}, 2), 'https://example.gov/a.pdf');
assert.equal(D.date('2026-09-17'), '17 Sept 2026');
assert.equal(D.sourcePage({...source,source_url:'https://example.gov/circulars'},2),'https://example.gov/circulars');
const compiled=read('foreign_visit').documents.find(d=>d.id==='delegation-foreign-2016-05-02');
assert.equal(compiled.compiled_copy,true);
assert.equal(D.sourcePage(compiled,1),'https://www.epfo.gov.in/circulars');
const html = fs.readFileSync('policies.html','utf8');
for (const asset of ['policies.css','policies.js','policies-data.js']) assert.ok(fs.existsSync(asset),asset);
assert.ok(html.includes('aria-label="Main navigation"'));
console.log('Policy catalogue data, dates, links, versions and static assets passed.');

const sopPolicies = D.filterPolicies(index.policies,'','','sops');
assert.ok(sopPolicies.some(p=>p.id==='inoperative_accounts'));
assert.ok(!sopPolicies.some(p=>p.id==='dearness'));
assert.equal(D.documentsAsOf(read('account_freezing'),'','sops').find(d=>d.id==='freeze-2024-07-04').sop_role,'deployment');
assert.equal(D.versionLabel({stated_version:'2.0',title:'Procedure'}),'Version 2.0');
assert.ok(index.sop_pending_sources.some(s=>s.id==='epfigms_legacy_manual' && s.issued_on===null));
assert.ok(index.sop_families.some(s=>s.id==='exemption_2026'));
assert.ok(!D.documentsAsOf(read('inoperative_accounts'),'2024-08-01','sops').some(d=>d.stated_version==='2.0'));
