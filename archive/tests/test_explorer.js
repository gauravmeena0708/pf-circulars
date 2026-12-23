const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

const context = vm.createContext({});
vm.runInContext(fs.readFileSync('explorer-data.js', 'utf8') + '\nthis.data = ExplorerData;', context);
const data = context.data;
const catalog = JSON.parse(fs.readFileSync('data/search/catalog.json', 'utf8'));
const assignmentAsset = JSON.parse(fs.readFileSync('data/topics/assignments.json', 'utf8'));
assert.ok(catalog.build_id, 'Search catalog must have a build ID');
assert.equal(assignmentAsset.build_id, catalog.build_id, 'Topic assignments must match the search catalog build');
for (const name of ['summary', 'network', 'milestones']) {
    const asset = JSON.parse(fs.readFileSync(`data/topics/${name}.json`, 'utf8'));
    assert.equal(asset.build_id, catalog.build_id, `Topic ${name} must match the search catalog build`);
}
const assignments = assignmentAsset.rows;
const documents = catalog.documents;
assert.equal(assignments.length, documents.length);
const filters = {
    activeTier: 'policy', selectedFY: '2025-2026', selectedDivision: 'HRM', selectedDocType: ''
};

const rows = data.filterRows(assignments, filters);
assert.equal(rows.length, assignments.filter(row =>
    row[4] === '2025-2026' && row[6] === 'policy' && row[7] === 'HRM').length);
assert(rows.length < assignments.filter(row => row[7] === 'HRM').length);
const summary = data.summarize(rows, documents);
assert.equal([...summary.subtopics.values()].reduce((a, b) => a + b, 0), rows.length);
assert.equal(summary.years['2025-2026'].HRM, rows.length);
assert.equal(data.filterRows(assignments, { ...filters, selectedDocType: 'Missing' }).length, 0);
assert.equal(data.summarize([], documents).subtopics.size, 0);

const network = {
    nodes: [],
    links: [{ source: 'a', target: 'b', value: 100, document_ids: [1, 2, 3], example_ids: [1] }]
};
const filtered = data.filterNetwork(network, [[2], [3]]);
assert.equal(filtered.links[0].value, 2);
assert.equal(filtered.links[0].example_ids.join(','), '2,3');
assert.equal(data.filterNetwork(network, []).links.length, 0);

const counts = data.countTiers(assignments);
assert.equal(counts.all, documents.length);
assert.equal(counts.policy + counts.admin, counts.all, 'Every circular is public or internal');

// Each milestone must open its own circulars, and each circular must contain the phrase it was checked against.
const texts = {};
for (const file of fs.readdirSync('data').filter(name => /^index-.*\.json$/.test(name))) {
    Object.assign(texts, JSON.parse(fs.readFileSync(`data/${file}`, 'utf8')));
}
const plain = text => text.toLowerCase().replace(/[^\p{L}\p{M}\p{N}]+/gu, '');
const { eras, milestones } = JSON.parse(fs.readFileSync('data/topics/milestones.json', 'utf8'));
assert.ok(milestones.length > 0);
for (const milestone of milestones) {
    assert.ok(eras.some(era => era.id === milestone.era), `${milestone.id} has no period`);
    assert.ok(milestone.circular_ids.length > 0, `${milestone.id} has no circulars`);
    assert.equal(milestone.impact, undefined);
    milestone.circular_ids.forEach((id, i) => {
        const doc = documents[id];
        const text = [doc[5], doc[4]].map(link => texts[link]?.ocr_content || '').join(' ');
        assert.ok(plain(text).includes(plain(milestone.checked_text[i])),
            `${milestone.id}: "${milestone.checked_text[i]}" is not in ${doc[2]}`);
    });
}

const requests = new Set(assignmentAsset.rti_request_ids);
assert.ok(requests.size > 0);
for (const row of assignments) {
    if (row[2] === 'rti_act' || requests.has(row[0])) assert.equal(row[6], 'admin');
    if (!requests.has(row[0])) continue;
    const shown = JSON.stringify(data.displayNames(row[0], documents[row[0]], requests));
    assert.ok(!shown.includes(documents[row[0]][1]), 'An RTI request must not show its title');
}
const example = [0, 'Supply of information - Shri A Person', 'RTI/A Person/1'];
assert.ok(!JSON.stringify(data.displayNames(7, example, new Set([7]))).includes('Person'));
assert.equal(data.displayNames(7, example, new Set()).title, example[1]);
console.log('Explorer filter and count checks passed.');
