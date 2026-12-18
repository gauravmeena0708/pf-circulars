// Tests for map-data.js against the published MAP bundle in data/map/.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const D = require('../map-data.js');

const read = name => JSON.parse(fs.readFileSync(`data/map/${name}`, 'utf8'));
const manifest = read('manifest.json');
const links = read('links.json');
const parts = manifest.parts.map(p => read(p.file));

// Manifest and files agree.
assert.equal(manifest.parts.length, 7);
for (const p of manifest.parts) assert.ok(fs.existsSync(`data/map/${p.file}`), p.file);
assert.equal(links.links.length, manifest.links.links);

// Every link points to a known circular, and every paragraph link to a paragraph that exists.
const known = new Map(parts.map(p => [p.id, new Set(p.chapters.flatMap(c => [`chapter ${c.n}`, ...c.items.map(i => i.num)]))]));
for (const link of links.links) {
    assert.ok(links.circulars[link.circular], `circular ${link.circular}`);
    if (link.para && known.has(link.part)) assert.ok(known.get(link.part).has(link.para), `${link.part} ${link.para}`);
}

// Hash routing round trip.
assert.deepEqual(D.parseHash('#map-part-1/14.6.4'), { part: 'map-part-1', para: '14.6.4' });
assert.deepEqual(D.parseHash(D.hashFor('map-part-3', 'chapter 6')), { part: 'map-part-3', para: 'chapter 6' });
assert.deepEqual(D.parseHash('#map-part-2b'), { part: 'map-part-2b', para: null });
assert.deepEqual(D.parseHash('#pension-manual/2.4.1'), { part: 'pension-manual', para: '2.4.1' });
assert.equal(D.parseHash('#changes'), null);

// Search: a paragraph number ranks first; words must all appear.
assert.equal(D.search(parts, '14.6.4')[0].num, '14.6.4');
const hits = D.search(parts, 'overpayment review committee');
assert.ok(hits.length && hits.every(h => /overpayment/i.test(h.text + h.heading)));
assert.equal(D.search(parts, '').length, 0);

// History of Part I 14.6 is in date order and only holds changes.
const h = D.history(links, 'map-part-1', '14.6');
assert.ok(h.length >= 3);
assert.ok(h.every(x => D.CHANGES.includes(x.link.relation)));
const dates = h.map(x => x.date).filter(Boolean);
assert.deepEqual(dates, [...dates].sort());

// Badges for circular search rows: the OPRC circular is linked to Part I 14.6.2.
const byPdf = D.referencesByPdf(links);
const oprc = Object.values(links.circulars).find(c => /Over Payment Review Committee/i.test(c.subject));
assert.ok(oprc && byPdf.get(oprc.english_pdf_link).some(r => r.para === '14.6.2'));

// Links grouped by paragraph, changes listed before citations.
const byPara = D.indexLinks(links);
const list = byPara.get('map-part-1 14.6.4');
assert.ok(list.length >= 2 && D.CHANGES.includes(list[0].relation));

console.log('map page tests passed');
