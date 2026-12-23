(function (root) {
  'use strict';
  const api = {
    documentsAsOf(policy, cutoff = '', view = 'policies') {
      return (policy.documents || []).filter(d => (!cutoff || d.issued_on <= cutoff) && (view !== 'sops' || d.sop_family));
    },
    filterPolicies(policies, query = '', cutoff = '', view = 'policies') {
      const terms = query.trim().toLocaleLowerCase().split(/\s+/u).filter(Boolean);
      const inLabel = p => terms.length > 0 && terms.every(term => p.label.toLocaleLowerCase().includes(term));
      const found = policies.filter(p => {
        const documents=api.documentsAsOf(p,cutoff,view);
        if (view === "sops" && !documents.length) return false;
        const text = [p.label, p.scope, ...documents.flatMap(d => [d.title, d.circular_no])]
          .filter(Boolean).join(' ').toLocaleLowerCase();
        return terms.every(term => text.includes(term));
      });
      // A topic named in the search comes before those that only mention it.
      return [...found.filter(inLabel), ...found.filter(p => !inLabel(p))];
    },
    safeUrl(value) {
      try {
        const url = new URL(value);
        return ['https:', 'http:'].includes(url.protocol) && !url.username && !url.password ? url.href : '';
      } catch { return ''; }
    },
    sourcePage(document, page) {
      const value = api.safeUrl(document.source_url);
      if (!value) return '';
      if (document.compiled_copy || !Number.isInteger(page) || page < 1 || !document.evidence_pages.includes(page)) return value;
      const url = new URL(value);
      if (!url.pathname.toLowerCase().endsWith('.pdf')) return value;
      url.hash = 'page=' + page;
      return url.href;
    },
    versionLabel(document) {
      if (document.stated_version) return "Version " + document.stated_version;
      const value = [document.title, document.version_label].filter(Boolean).join(' ');
      const match = /\b(?:SOP\s+)?version\s+(\d+(?:\.\d+)*)\b/i.exec(value);
      return match ? 'Version ' + match[1] : '';
    },
    visibleRelationships(policy, cutoff = '', view = 'policies') {
      const ids = new Set(api.documentsAsOf(policy, cutoff, view).map(d => d.id));
      const targets = new Set(api.documentsAsOf(policy, cutoff).map(d => d.id));
      return (policy.relationships || []).filter(r => ids.has(r.source) && targets.has(r.target));
    },
    date(value) {
      return value ? new Intl.DateTimeFormat('en-GB', {day:'numeric',month:'short',year:'numeric',timeZone:'UTC'}).format(new Date(value + 'T00:00:00Z')) : 'Not established';
    }
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PolicyData = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
