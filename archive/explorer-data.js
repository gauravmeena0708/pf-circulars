const ExplorerData = {
    // Papers on one person's RTI request often name that person in the title or number.
    // assignments.json lists them, and the hub shows this wording instead.
    displayNames(id, doc, requestIds) {
        if (requestIds.has(id)) {
            return { title: 'Right to Information request (details hidden)', number: 'RTI', attachment: 'Attachment' };
        }
        return { title: doc[1] || 'Untitled Circular', number: doc[2] || '—', attachment: doc[12] || 'Attachment' };
    },

    countTiers(rows) {
        const counts = { all: rows.length, policy: 0, admin: 0 };
        for (const row of rows) counts[row[6]] += 1;
        return counts;
    },

    filterRows(rows, filters) {
        return rows.filter(row =>
            (filters.activeTier === 'all' || row[6] === filters.activeTier) &&
            (!filters.selectedFY || row[4] === filters.selectedFY) &&
            (!filters.selectedDivision || row[7] === filters.selectedDivision) &&
            (!filters.selectedDocType || row[9] === filters.selectedDocType)
        );
    },

    summarize(rows, documents) {
        const domains = new Set();
        const subtopics = new Map();
        const divisions = {};
        const years = {};
        let bilingual = 0;
        for (const row of rows) {
            domains.add(row[1]);
            const key = `${row[1]}:${row[2]}`;
            subtopics.set(key, (subtopics.get(key) || 0) + 1);
            divisions[row[7]] = (divisions[row[7]] || 0) + 1;
            years[row[4]] ||= {};
            years[row[4]][row[7]] = (years[row[4]][row[7]] || 0) + 1;
            const doc = documents[row[0]];
            if (doc[4] && doc[5]) bilingual += 1;
        }
        return { domains, subtopics, divisions, years, bilingual };
    },

    filterNetwork(network, rows) {
        const ids = new Set(rows.map(row => row[0]));
        const links = network.links.map(link => {
            const documentIds = (link.document_ids || link.example_ids || []).filter(id => ids.has(id));
            return { ...link, value: documentIds.length, example_ids: documentIds, document_ids: documentIds };
        }).filter(link => link.value > 0);
        return { nodes: network.nodes, links };
    }
};
