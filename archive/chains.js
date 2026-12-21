// Chains of circulars joined by recorded relationships, for the policy history diagram.
// Keep in step with frontend/src/chains.js, which applies the same rules in the chatbot.
'use strict';
(function (root) {
    // A relationship runs from the later circular (source) to the earlier one it acts on (target).
    const TYPES = ['supersedes', 'partially_modifies', 'clarifies', 'references'];

    // What a checked relationship says about the earlier circular. Unresolved ones change nothing:
    // a later issue, or an unchecked link, never marks an earlier instruction as replaced.
    function laterChange(id, relationships) {
        const checked = relationships.filter(r => r.target === id && r.verification === 'source_checked');
        if (checked.some(r => r.type === 'supersedes')) return 'superseded';
        if (checked.some(r => r.type === 'partially_modifies')) return 'modified';
        return 'none';
    }

    // The checked supersessions and partial changes of this circular, oldest first, each with the later circular
    // that states it. `scope` is the recorded summary of what that circular changes.
    function laterChanges(id, relationships, documents) {
        const docs = new Map(documents.map(d => [d.id, d]));
        return relationships
            .filter(r => r.target === id && r.verification === 'source_checked' && docs.has(r.source)
                && (r.type === 'supersedes' || r.type === 'partially_modifies'))
            .map(r => ({type: r.type, scope: r.scope || '', evidence: r.evidence || null, by: docs.get(r.source)}))
            .sort((a, b) => a.by.issued_on.localeCompare(b.by.issued_on) || a.by.id.localeCompare(b.by.id));
    }

    function buildChains(documents, relationships) {
        const docs = new Map(documents.map(d => [d.id, d]));
        const rels = relationships.filter(r =>
            TYPES.includes(r.type) && r.source !== r.target && docs.has(r.source) && docs.has(r.target));
        const parent = new Map();
        const find = x => {
            while (parent.get(x) !== x) { parent.set(x, parent.get(parent.get(x))); x = parent.get(x); }
            return x;
        };
        for (const r of rels) {
            for (const id of [r.source, r.target]) if (!parent.has(id)) parent.set(id, id);
            parent.set(find(r.source), find(r.target));
        }
        const groups = new Map();
        for (const id of parent.keys()) {
            const key = find(id);
            groups.set(key, [...(groups.get(key) || []), id]);
        }
        const order = (a, b) => a.issued_on.localeCompare(b.issued_on) || a.id.localeCompare(b.id);
        const lanes = [...groups.values()].map(ids => {
            const nodes = ids.map(id => docs.get(id)).sort(order);
            const at = new Map(nodes.map((d, i) => [d.id, i]));
            const arcs = rels.filter(r => at.has(r.source))
                .map(r => ({ ...r, from: at.get(r.source), to: at.get(r.target) }))
                .sort((a, b) => Math.abs(a.from - a.to) - Math.abs(b.from - b.to));
            return {
                nodes: nodes.map(d => ({ doc: d, change: laterChange(d.id, rels), changes: laterChanges(d.id, rels, documents) })),
                arcs,
                newest: nodes[nodes.length - 1].issued_on,
            };
        }).sort((a, b) => b.newest.localeCompare(a.newest) || b.nodes.length - a.nodes.length);
        const linked = lanes.reduce((n, lane) => n + lane.nodes.length, 0);
        return { lanes, linked, unlinked: documents.length - linked };
    }

    // The newest `limit` stops of a lane, and the arcs between them.
    function visible(lane, limit) {
        const skip = Math.max(0, lane.nodes.length - limit);
        return {
            hidden: skip,
            nodes: lane.nodes.slice(skip),
            arcs: lane.arcs.filter(a => a.from >= skip && a.to >= skip)
                .map(a => ({ ...a, from: a.from - skip, to: a.to - skip })),
        };
    }

    const api = { TYPES, laterChange, laterChanges, buildChains, visible };
    if (typeof module === 'object' && module.exports) module.exports = api;
    else root.PolicyChains = api;
})(typeof window !== 'undefined' ? window : globalThis);
