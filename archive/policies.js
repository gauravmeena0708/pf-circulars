/* global PolicyData */
'use strict';
(() => {
  const D = PolicyData, $ = id => document.getElementById(id);
  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k,v]) => { if (v != null) node.setAttribute(k, String(v)); });
    children.flat(Infinity).filter(c => c != null && c !== false).forEach(c => node.append(c));
    return node;
  }
  const array = value => Array.isArray(value) ? [...value] : value ? [value] : [];
  const link = (url, label, cls = '') => D.safeUrl(url)
    ? el('a', {href:D.safeUrl(url),class:cls,target:'_blank',rel:'noopener noreferrer'},label) : null;
  const pill = (text,kind = '') => el('span',{class:'pill ' + kind},text);
  const details = (title,...body) => el('details',{},el('summary',{},title),...body);
  const cache = new Map();
  let index = [], selected = '', requestedDocument = '', request = 0, newest = true;
  let view = 'policies', inventory = {};
  const params = new URLSearchParams(location.search);
  view = params.get('view') === 'sops' ? 'sops' : 'policies';
  $('query').value = params.get('q') || '';
  const cutoff = params.get('as_of') || '';
  if (/^\d{4}-\d{2}-\d{2}$/.test(cutoff)) $('as-of').value = cutoff;

  function readHash() {
    try { [selected, requestedDocument = ''] = location.hash.slice(1).split('/').map(decodeURIComponent); }
    catch { selected = ''; requestedDocument = ''; }
  }
  function saveLocation() {
    const params = new URLSearchParams();
    if (view === 'sops') params.set('view','sops');
    if ($('query').value.trim()) params.set('q', $('query').value.trim());
    if ($('as-of').value) params.set('as_of', $('as-of').value);
    const hash = selected ? '#' + encodeURIComponent(selected) + (requestedDocument ? '/' + encodeURIComponent(requestedDocument) : '') : '';
    history.replaceState(null, '', location.pathname + (params.size ? '?' + params : '') + hash);
  }
  function renderList() {
    const results = D.filterPolicies(index, $('query').value, $('as-of').value, view);
    $('result-count').textContent = results.length + ' of ' + index.length;
    if (!results.some(p => p.id === selected)) {
      selected = results[0]?.id || '';
      requestedDocument = '';
    }
    $('policy-list').replaceChildren(...results.map(p => {
      const docs = D.documentsAsOf(p, $('as-of').value, view);
      const latest = docs.reduce((a,d) => d.issued_on > a ? d.issued_on : a, '');
      return el('button',{class:'policy-card','data-policy':p.id,'aria-pressed':String(p.id === selected)},
        el('strong',{},p.label),el('small',{},
          el('span',{},docs.length + ' document entries'),el('span',{},'·'),
          el('span',{},docs.filter(d => d.has_page_text).length + ' with page text')),
        el('span',{class:'latest'},latest ? 'Latest recorded issue · ' + D.date(latest) : 'No issue by the selected date'));
    }));
    if (!results.length) $('policy-list').append(el('p',{class:'empty'},'No matching collections. Try a shorter search or clear the date.'));
    $('mobile-policy').replaceChildren(...results.map(p => el('option',{value:p.id},p.label)));
    $('mobile-policy').value = selected;
    if(view==='sops' && !results.length && $('query').value) $('sop-gaps').querySelector('details')?.setAttribute('open','');
    saveLocation();
  }
  function relationNodes(policy, doc, relations) {
    const verbs = {supersedes:'Supersedes',partially_modifies:'Partially modifies',clarifies:'Clarifies',references:'References'};
    const docs = new Map(policy.documents.map(d => [d.id,d]));
    return relations.filter(r => r.source === doc.id).map(r => {
      const target = docs.get(r.target), checked = r.verification === 'source_checked';
      const page = r.evidence?.page_number;
      return el('div',{class:'change'},
        el('div',{class:'change-title'},(verbs[r.type] || r.type) + ' · ' + (target?.title || r.target)),
        el('p',{},r.scope),
        pill(checked ? 'Relationship quote checked' : 'Relationship unverified',checked ? '' : 'warn'),
        checked && !doc.compiled_copy && doc.evidence_pages.includes(page) ? link(D.sourcePage(doc,page),'Evidence · PDF page ' + page) : null,
        r.evidence?.quote ? details('Read the recorded quote',el('blockquote',{},r.evidence.quote)) : null);
    });
  }
  function entry(policy, doc, relations) {
    const version = D.versionLabel(doc), first = doc.evidence_pages[0];
    const availability = doc.compiled_copy ? 'Compiled copy' : doc.has_page_text ? 'Source page text available' : 'Original page text missing';
    const notes = array(doc.notes);
    const effective = doc.effective_date_evidence;
    if (doc.document_role === 'consultation') notes.unshift('Consultation draft. It is not operative evidence.');
    return el('article',{class:'entry',id:'doc-' + doc.id},
      el('div',{class:'date-line'},el('time',{datetime:doc.issued_on},D.date(doc.issued_on)),
        version ? pill(version) : null,doc.document_role === 'consultation' ? pill('Consultation draft','warn') : null),
      el('h4',{},doc.title),
      doc.sop_role ? pill(({sop:'SOP',deployment:'Deployment letter',implementation:'Implementation circular',clarification:'Clarification',faq:'FAQ',procedure:'Procedure',related_instruction:'Related instruction'})[doc.sop_role] || doc.sop_role,'neutral') : null,
      el('div',{class:'ref'},(doc.circular_no || 'Circular number not recorded') + (doc.authority ? ' · ' + doc.authority : '')),
      el('div',{class:'dates'},el('span',{},'Stated effective date ',el('strong',{},doc.effective_from ? D.date(doc.effective_from) : 'Not established')),
        doc.publication_date && doc.publication_date !== doc.issued_on ? el('span',{},'Published ' + D.date(doc.publication_date)) : null),
      effective?.quote ? details(doc.compiled_copy ? 'Effective-date evidence in compiled copy' : 'Effective-date evidence · PDF page ' + effective.page_number,el('p',{},effective.quote),
        link(D.sourcePage(doc,effective.page_number),'View the evidence ↗')) : null,
      el('div',{class:'source-actions'},link(D.sourcePage(doc,first),'View cited source ↗','source-link'),
        pill(availability,doc.has_page_text && !doc.compiled_copy ? 'neutral' : 'warn'),
        el('button',{class:'copy-link','data-document':doc.id,'aria-label':'Copy a link to ' + doc.title},'Copy link')),
      doc.has_page_text ? el('div',{class:'evidence'},doc.compiled_copy ? 'Extracted from a compilation. Original page mapping is unavailable.' : doc.evidence_pages.length + ' physical PDF page' + (doc.evidence_pages.length === 1 ? '' : 's') + ' with extracted text') : null,
      doc.version_label && doc.version_label !== doc.title && !version ? details('Recorded edition label',el('p',{},doc.version_label)) : null,
      relationNodes(policy,doc,relations),
      notes.length ? details('Source notes',notes.map(n => el('p',{},n))) : null);
  }
  function renderDetail(policy) {
    const cutoff = $('as-of').value;
    const docs = D.documentsAsOf(policy,cutoff,view).sort((a,b) => (newest ? -1 : 1) * (a.issued_on.localeCompare(b.issued_on) || a.id.localeCompare(b.id)));
    const relationships = D.visibleRelationships(policy,cutoff,view);
    const order = el('select',{id:'history-order','aria-label':'Timeline order'},
      el('option',{value:'newest'},'Newest first'),el('option',{value:'oldest'},'Oldest first'));
    order.value = newest ? 'newest' : 'oldest';
    order.addEventListener('change',e => { newest = e.target.value === 'newest'; renderDetail(policy); });
    $('policy-detail').replaceChildren(
      el('header',{class:'detail-header'},el('span',{class:'eyebrow'},'POLICY COLLECTION'),el('h2',{},policy.label),
        el('p',{class:'scope'},policy.scope),
        el('div',{class:'detail-meta'},el('span',{},docs.length + ' document entries'),
          el('span',{},relationships.filter(r => r.verification === 'source_checked').length + ' checked relationships'),
          policy.reviewed_on ? el('span',{},'Collection reviewed ' + D.date(policy.reviewed_on)) : null)),
      el('details',{class:'limits'},el('summary',{},'Coverage and limitations' + (policy.limitations.length ? ' · ' + policy.limitations.length + ' notes' : '')),
        el('ul',{},policy.limitations.map(l => el('li',{},l)))),
      el('div',{class:'history-heading'},el('h3',{},'Document history'),order),
      el('p',{class:'history-note'},'Dates show when instructions were issued. A later issue does not itself supersede an earlier one. Version numbers appear only when recorded.'),
      docs.length ? el('div',{class:'timeline'},docs.map(d => entry(policy,d,relationships)))
        : el('p',{class:'empty'},'No source documents were issued by this date in the collection. Try a later date or clear the filter.'));
    if (requestedDocument) {
      const target = document.getElementById('doc-' + requestedDocument);
      if (target) target.scrollIntoView({block:'center',behavior:'auto'});
    }
  }
  async function showSelected() {
    const ticket = ++request;
    if (!selected) {
      $('policy-detail').replaceChildren(el('p',{class:'empty'},'No matching policy. Clear the filters to browse all collections.'));
      return;
    }
    $('policy-detail').setAttribute('aria-busy','true');
    try {
      const id = selected;
      if (!cache.has(id)) {
        const response = await fetch('data/policies/' + encodeURIComponent(id) + '.json');
        if (!response.ok) throw new Error('Collection download failed');
        cache.set(id,await response.json());
      }
      if (ticket === request) renderDetail(cache.get(id));
    } catch {
      if (ticket === request) $('policy-detail').replaceChildren(el('p',{class:'empty'},'This collection could not be loaded. Reload the page to try again.'));
    } finally {
      if (ticket === request) $('policy-detail').removeAttribute('aria-busy');
    }
  }
  function choose(id) { selected = id; requestedDocument = ''; renderList(); showSelected(); }
  $('policy-list').addEventListener('click',e => { const b = e.target.closest('[data-policy]'); if (b) choose(b.dataset.policy); });
  $('mobile-policy').addEventListener('change',e => choose(e.target.value));
  $('filters').addEventListener('submit',e => e.preventDefault());
  $('query').addEventListener('input',() => { requestedDocument = ''; renderList(); showSelected(); });
  $('as-of').addEventListener('change',() => { requestedDocument = ''; renderList(); showSelected(); });
  $('filters').addEventListener('reset',() => { setTimeout(() => { $('query').value = ''; $('as-of').value = ''; requestedDocument = ''; renderList(); showSelected(); },0); });
  $('policy-detail').addEventListener('click',async e => {
    const button = e.target.closest('[data-document]');
    if (!button) return;
    requestedDocument = button.dataset.document;
    saveLocation();
    try { await navigator.clipboard.writeText(location.href); button.textContent = 'Link copied'; }
    catch { button.textContent = 'Link shown in address bar'; }
  });
  window.addEventListener('hashchange',() => { readHash(); renderList(); showSelected(); });
  function renderView() {
    const isSop=view==='sops';
    $('page-title').textContent=isSop?'SOPs & procedures':'Policies & versions';
    document.title=(isSop?'SOPs & procedures':'Policies & versions')+' · EPFO Circular Archive';
    document.querySelector('.intro').textContent=isSop?'Browse SOP originals, recorded versions, amendments, FAQs and deployment instructions.':'Explore policy histories, follow recorded changes and open the evidence behind each instruction.';
    document.querySelectorAll('[data-view]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===view)));
    document.querySelectorAll('.pf-nav a[href^="policies.html"]').forEach(a=>{const sop=a.getAttribute('href').includes('view=sops');if(sop===isSop)a.setAttribute('aria-current','page');else a.removeAttribute('aria-current');});
    const docs=index.flatMap(p=>D.documentsAsOf(p,'',view));
    const count=isSop?(inventory.sop_families||[]).length:index.length;
    $('stats').replaceChildren(...[[count,isSop?'SOP families':'policy collections'],[docs.length,'document entries'],[docs.filter(d=>d.has_page_text).length,'entries with page text']]
      .map(([n,label])=>el('span',{},el('strong',{},String(n)),label)));
    $('sop-gaps').hidden=!isSop;
    if(isSop) $('sop-gaps').replaceChildren(el('details',{class:'limits'},
      el('summary',{},'Sources still under review · '+(inventory.sop_pending_sources||[]).length),
      el('p',{},'These references have no established issue date or lack an operative original. They are outside the dated evidence below.'),
      el('ul',{},(inventory.sop_pending_sources||[]).map(p=>el('li',{},el('strong',{},p.title),' — '+p.reason+' ',link(p.source_url,'View reference ↗'))))));
  }
  document.querySelector('.view-switch').addEventListener('click',e=>{
    const b=e.target.closest('[data-view]');if(!b)return;
    view=b.dataset.view;requestedDocument='';renderView();renderList();showSelected();
  });
  async function init() {
    try {
      const response = await fetch('data/policies/index.json');
      if (!response.ok) throw new Error('Catalogue download failed');
      const data = await response.json();
      index = data.policies;
      inventory = data;
      renderView();
      readHash();
      if (!index.some(p => p.id === selected)) selected = index[0]?.id || '';
      renderList();
      await showSelected();
    } catch {
      $('stats').textContent = 'Catalogue unavailable';
      $('load-error').hidden = false;
      $('load-error').textContent = 'The policy catalogue could not be loaded. Reload the page to try again.';
    }
  }
  init();
})();
