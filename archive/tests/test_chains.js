// Run from _site (or archive): node ../archive/tests/test_chains.js
'use strict';
const assert = require('node:assert/strict');
const path = require('node:path');
const C = require(path.join(__dirname, '..', 'chains.js'));

const doc = (id, issued_on) => ({ id, issued_on, title: id });
const rel = (source, target, type, verification = 'source_checked') => ({ source, target, type, verification, scope: source + ' changes ' + target });
const docs = [doc('a', '2020-01-01'), doc('b', '2021-01-01'), doc('c', '2022-01-01'), doc('d', '2023-01-01'),
    doc('x', '2019-01-01'), doc('y', '2024-06-01'), doc('lonely', '2025-01-01')];
const chains = C.buildChains(docs, [
    rel('b', 'a', 'partially_modifies'),
    rel('c', 'b', 'supersedes'),
    rel('d', 'c', 'supersedes', 'unresolved'),
    rel('y', 'x', 'references'),
    rel('y', 'gone', 'supersedes'),       // target outside the collection or the date: ignored
]);
assert.equal(chains.lanes.length, 2);
assert.equal(chains.linked, 6);
assert.equal(chains.unlinked, 1);
// Lanes: newest first; stops in issue order.
assert.deepEqual(chains.lanes[0].nodes.map(n => n.doc.id), ['x', 'y']);
const lane = chains.lanes[1];
assert.deepEqual(lane.nodes.map(n => n.doc.id), ['a', 'b', 'c', 'd']);
// Only checked relationships change the state of the earlier circular; an unresolved one does not.
assert.deepEqual(lane.nodes.map(n => n.change), ['modified', 'superseded', 'none', 'none']);
// A reference never marks a change, and recency alone never does.
assert.deepEqual(chains.lanes[0].nodes.map(n => n.change), ['none', 'none']);
// Arcs carry stop positions, from the later circular to the earlier one.
assert.deepEqual(lane.arcs.map(a => [a.from, a.to]).sort(), [[1, 0], [2, 1], [3, 2]]);
// The newest stops of a long chain stay visible; arcs to hidden stops are dropped.
const shown = C.visible(lane, 2);
assert.equal(shown.hidden, 2);
assert.deepEqual(shown.nodes.map(n => n.doc.id), ['c', 'd']);
assert.deepEqual(shown.arcs.map(a => [a.from, a.to]), [[1, 0]]);
assert.equal(C.buildChains([doc('a', '2020-01-01')], []).lanes.length, 0);
// Each earlier circular carries the checked changes stated by later ones, with what they change.
assert.deepEqual(lane.nodes.map(n => n.changes.map(c => [c.type, c.by.id, c.scope])),
    [[['partially_modifies', 'b', 'b changes a']], [['supersedes', 'c', 'c changes b']], [], []]);
// References and unresolved links are not changes.
assert.deepEqual(C.laterChanges('x', [rel('y', 'x', 'references')], docs), []);
assert.deepEqual(C.laterChanges('c', [rel('d', 'c', 'supersedes', 'unresolved')], docs), []);
// Several changes are listed oldest first.
assert.deepEqual(C.laterChanges('a', [rel('d', 'a', 'supersedes'), rel('b', 'a', 'partially_modifies')], docs).map(c => c.by.id), ['b', 'd']);
console.log('Chain building passed.');
