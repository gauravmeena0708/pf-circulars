(function (root) {
  'use strict';
  const api = {
    documentsAsOf(policy, cutoff = '') {
      return (policy.documents || []).filter(d => !cutoff || d.issued_on <= cutoff);
    },
    filterPolicies(policies, query = '', cutoff = '') {
      const terms = query.trim().toLocaleLowerCase().split(/\s+/u).filter(Boolean);
      return policies.filter(p => {
        const text = [p.label, p.scope, ...api.documentsAsOf(p, cutoff).flatMap(d => [d.title, d.circular_no])]
          .filter(Boolean).join(' ').toLocaleLowerCase();
        return terms.every(term => text.includes(term));
      });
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
      const value = [document.title, document.version_label].filter(Boolean).join(' ');
      const match = /\b(?:SOP\s+)?version\s+(\d+(?:\.\d+)*)\b/i.exec(value);
      return match ? 'Version ' + match[1] : '';
    },
    visibleRelationships(policy, cutoff = '') {
      const ids = new Set(api.documentsAsOf(policy, cutoff).map(d => d.id));
      return (policy.relationships || []).filter(r => ids.has(r.source) && ids.has(r.target));
    },
    date(value) {
      return value ? new Intl.DateTimeFormat('en-GB', {day:'numeric',month:'short',year:'numeric',timeZone:'UTC'}).format(new Date(value + 'T00:00:00Z')) : 'Not established';
    }
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.PolicyData = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
