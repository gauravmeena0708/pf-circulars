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
  function sourceLink(doc, page, label, cls = '') {
    if (!D.safeUrl(doc.source_url)) return null;
    // Resolve the original path before sourcePage adds the evidence fragment.
    const resolved = window.officialPdf(doc.source_url);
    const href = D.sourcePage({...doc, source_url:resolved.href}, page);
    if (!href) return null;
    const archived = resolved.kind === 'archived';
    return el('a', {href,class:cls,target:'_blank',rel:'noopener noreferrer',
      title:archived ? 'The Internet Archive may have a saved copy.' : null},
      archived ? label.replace(' ↗','') + ' (Internet Archive) ↗' : label);
  }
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
        checked && !doc.compiled_copy && doc.evidence_pages.includes(page) ? sourceLink(doc,page,'Evidence · PDF page ' + page) : null,
        r.evidence?.quote ? details('Read the recorded quote',el('blockquote',{},r.evidence.quote)) : null);
    });
  }
  // On the earlier circular: each later circular that states it supersedes or partly changes it, and what it changes.
  function changedLater(policy, doc, relations) {
    const changes = PolicyChains.laterChanges(doc.id, relations, policy.documents);
    if (!changes.length) return null;
    const verbs = {supersedes:'Superseded by',partially_modifies:'Partly changed by'};
    return el('div',{class:'changed-later' + (changes.some(c => c.type === 'supersedes') ? ' superseded' : '')},
      el('div',{class:'changed-later-head'},changes.length === 1 ? 'A later circular states a change to this one' : changes.length + ' later circulars state changes to this one'),
      changes.map(c => el('div',{class:'change later ' + c.type},
        el('div',{class:'change-title'},verbs[c.type] + ' · ',
          el('button',{type:'button',class:'goto','data-goto':c.by.id,'aria-label':'Go to ' + D.date(c.by.issued_on) + ', ' + c.by.title},D.date(c.by.issued_on) + ' ' + c.by.title)),
        c.scope ? el('p',{},c.scope) : null,
        c.evidence?.quote ? details('Read the quote from the later circular',el('blockquote',{},c.evidence.quote)) : null)));
  }
  function laterSummary(changes) {
    const verbs = {supersedes:'superseded by',partially_modifies:'partly changed by'};
    return changes.map(c => verbs[c.type] + ' ' + D.date(c.by.issued_on) + ' ' + c.by.title + (c.scope ? ': ' + c.scope : '')).join('; ');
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
        sourceLink(doc,effective.page_number,'View the evidence ↗')) : null,
      el('div',{class:'source-actions'},sourceLink(doc,first,'View cited source ↗','source-link'),
        doc.reading_key ? el('a',{class:'source-link',href:'./?doc=' + encodeURIComponent(doc.reading_key),
          target:'_blank',rel:'noopener noreferrer'},'Read reproduced text ↗') : null,
        pill(availability,doc.has_page_text && !doc.compiled_copy ? 'neutral' : 'warn'),
        el('button',{class:'copy-link','data-document':doc.id,'aria-label':'Copy a link to ' + doc.title},'Copy link')),
      doc.has_page_text ? el('div',{class:'evidence'},doc.compiled_copy ? 'Extracted from a compilation. Original page mapping is unavailable.' : doc.evidence_pages.length + ' physical PDF page' + (doc.evidence_pages.length === 1 ? '' : 's') + ' with extracted text') : null,
      doc.version_label && doc.version_label !== doc.title && !version ? details('Recorded edition label',el('p',{},doc.version_label)) : null,
      changedLater(policy,doc,relations),
      relationNodes(policy,doc,relations),
      notes.length ? details('Source notes',notes.map(n => el('p',{},n))) : null);
  }

  // Chains of linked circulars, drawn above the card list. Stops are evenly spaced (order, not a time scale).
  const CHAIN_TYPES = {supersedes:['✕','supersedes'],partially_modifies:['△','partly modifies'],clarifies:['?','clarifies'],references:['↗','refers to']};
  const CHAIN_STATE = {superseded:'Later circular states supersession',modified:'Later circular states a partial change',none:'No later change recorded'};
  const SVG = 'http://www.w3.org/2000/svg', STOP = 150, LIMIT = 8;
  const expanded = new Set();
  function svg(tag, attrs = {}, ...children) {
    const node = document.createElementNS(SVG, tag);
    Object.entries(attrs).forEach(([k,v]) => node.setAttribute(k, String(v)));
    children.forEach(c => node.append(c));
    return node;
  }
  function laneRail(arcs, count, key) {
    const lift = span => Math.min(96, 24 + 16 * (span - 1));
    const height = Math.max(36, ...arcs.map(a => lift(Math.abs(a.from - a.to)))) + 26, y = height - 10;
    const x = i => STOP / 2 + i * STOP;
    const marks = Object.keys(CHAIN_TYPES).map(t => svg('marker',{id:`ah-${key}-${t}`,viewBox:'0 0 8 8',refX:4,refY:4,markerWidth:7,markerHeight:7,orient:'auto-start-reverse'},
      svg('path',{d:'M0,0 L8,4 L0,8 z',class:'arrow ' + t})));
    const root = svg('svg',{width:count * STOP,height,class:'rail-svg','aria-hidden':'true',focusable:'false'},svg('defs',{},...marks),
      svg('line',{x1:x(0),x2:x(count - 1),y1:y,y2:y,class:'rail-line'}));
    for (const a of arcs) {
      const h = lift(Math.abs(a.from - a.to)), x1 = x(a.from), x2 = x(a.to), unresolved = a.verification !== 'source_checked';
      const [glyph, word] = CHAIN_TYPES[a.type];
      const label = glyph + ' ' + word + (unresolved ? ' (unresolved)' : '');
      const g = svg('g',{class:'arc ' + a.type + (unresolved ? ' unresolved' : '')},
        svg('title',{},word + (unresolved ? ' (unresolved)' : '') + (a.scope ? ': ' + a.scope : '')),
        svg('path',{d:`M${x1},${y - 6} C${x1},${y - h * 1.33} ${x2},${y - h * 1.33} ${x2},${y - 6}`,'marker-end':`url(#ah-${key}-${a.type})`}),
        svg('rect',{x:(x1 + x2) / 2 - label.length * 3.4 - 6,y:y - h - 9,width:label.length * 6.8 + 12,height:17,rx:8}),
        svg('text',{x:(x1 + x2) / 2,y:y - h + 3,'text-anchor':'middle'},label));
      root.append(g);
    }
    return root;
  }
  function chainLane(lane, n, policyId) {
    const key = policyId + ':' + lane.nodes[lane.nodes.length - 1].doc.id;
    const shown = PolicyChains.visible(lane, expanded.has(key) ? Infinity : LIMIT);
    const stops = shown.nodes.map(({doc,change,changes}) => el('li',{},
      el('button',{type:'button',class:'stop ' + change,'data-goto':doc.id,title:changes.length ? 'This circular was ' + laterSummary(changes) : null,
        'aria-label':D.date(doc.issued_on) + ', ' + doc.title + '. ' + (changes.length ? 'This circular was ' + laterSummary(changes) : CHAIN_STATE[change]) + '. Open its entry.'},
        el('span',{class:'stop-dot','aria-hidden':'true'}),
        el('time',{datetime:doc.issued_on},D.date(doc.issued_on)),
        el('span',{class:'stop-title'},doc.title),
        el('span',{class:'stop-state'},CHAIN_STATE[change]),
        !doc.has_page_text ? el('span',{class:'stop-chip'},'text missing') : null,
        doc.document_role === 'consultation' ? el('span',{class:'stop-chip'},'consultation draft') : null)));
    return el('div',{class:'lane'},
      el('div',{class:'lane-head'},el('strong',{},'Chain ' + n),el('span',{},lane.nodes.length + ' circulars, ' + lane.arcs.length + ' recorded link' + (lane.arcs.length === 1 ? '' : 's')),
        lane.nodes.length > LIMIT ? el('button',{type:'button',class:'lane-more','data-lane':key},
          shown.hidden ? 'Show all ' + lane.nodes.length + ' (' + shown.hidden + ' earlier hidden)' : 'Show the newest ' + LIMIT) : null),
      el('div',{class:'lane-scroll'},el('div',{class:'lane-track',style:'width:' + shown.nodes.length * STOP + 'px'},
        laneRail(shown.arcs, shown.nodes.length, key.replace(/[^a-z0-9_-]/gi,'-')),
        el('ol',{class:'lane-stops',style:'grid-template-columns:repeat(' + shown.nodes.length + ',' + STOP + 'px)'},stops))));
  }
  function chainText(chains, open) {
    const verbs = {supersedes:'supersedes',partially_modifies:'partly modifies',clarifies:'clarifies',references:'refers to'};
    return el('details',{class:'chain-text',open:open ? '' : null},el('summary',{},'Relationships as text'),
      el('ol',{},chains.lanes.map((lane,i) => el('li',{},el('strong',{},'Chain ' + (i + 1)),
        el('ul',{},[...lane.arcs].sort((a,b) => b.from - a.from).map(a => {
          const s = lane.nodes[a.from].doc, t = lane.nodes[a.to].doc;
          return el('li',{},D.date(s.issued_on) + ' ' + s.title + ' — ' + verbs[a.type] + ' (' + (a.verification === 'source_checked' ? 'quote checked' : 'unresolved') + ') — '
            + D.date(t.issued_on) + ' ' + t.title + (a.scope ? '. Scope: ' + a.scope : '') + (a.evidence?.page_number ? '. PDF page ' + a.evidence.page_number : ''));
        }))))));
  }
  function chainSection(policy, docs, relationships) {
    const chains = PolicyChains.buildChains(docs, relationships);
    if (!chains.lanes.length) return null;
    const narrow = window.matchMedia?.('(max-width: 640px)').matches;
    return el('section',{class:'chains','aria-labelledby':'chains-title'},
      el('div',{class:'chains-head'},el('h3',{id:'chains-title'},'How these circulars connect'),
        el('p',{},chains.linked + ' of ' + docs.length + ' entries are joined by recorded relationships, in ' + chains.lanes.length + ' chain' + (chains.lanes.length === 1 ? '' : 's')
          + '. ' + (chains.unlinked ? chains.unlinked + ' with no recorded relationship appear only in the list below. ' : '')
          + 'Arcs run from a later circular back to the one it acts on; stops are in issue order, not to scale. "No later change recorded" means none is recorded here, not that the instruction is in force.')),
      el('ul',{class:'chain-legend'},Object.entries(CHAIN_TYPES).map(([t,[g,w]]) => el('li',{class:'arc-key ' + t},el('i',{'aria-hidden':'true'}),g + ' ' + w)),
        el('li',{class:'arc-key unresolved'},el('i',{'aria-hidden':'true'}),'faint: relationship unresolved'),
        Object.entries(CHAIN_STATE).map(([k,v]) => el('li',{class:'stop-key ' + k},el('i',{'aria-hidden':'true'}),v))),
      el('div',{class:'lanes'},chains.lanes.map((lane,i) => chainLane(lane,i + 1,policy.id))),
      chainText(chains, narrow));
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
      chainSection(policy,docs,relationships),
      docs.length ? el('div',{class:'timeline'},docs.map(d => entry(policy,d,relationships)))
        : el('p',{class:'empty'},'No source documents were issued by this date in the collection. Try a later date or clear the filter.'));
    // Wide chains open at their newest stops.
    document.querySelectorAll('.lane-scroll').forEach(s => { s.scrollLeft = s.scrollWidth; });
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
  $('policy-detail').addEventListener('click',e => {
    const more = e.target.closest('[data-lane]');
    if (more) {
      const key = more.dataset.lane;
      if (expanded.has(key)) expanded.delete(key); else expanded.add(key);
      renderDetail(cache.get(selected));
      document.querySelector('[data-lane="' + CSS.escape(key) + '"]')?.focus();
      return;
    }
    const stop = e.target.closest('[data-goto]');
    const card = stop && document.getElementById('doc-' + stop.dataset.goto);
    if (!card) return;
    card.setAttribute('tabindex','-1');
    card.classList.remove('flash'); void card.offsetWidth; card.classList.add('flash');
    card.scrollIntoView({block:'center',behavior:window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth'});
    card.focus({preventScroll:true});
  });
  // Left and right arrows move between the stops of one chain.
  $('policy-detail').addEventListener('keydown',e => {
    const stop = e.target.closest?.('.stop');
    if (!stop || (e.key !== 'ArrowLeft' && e.key !== 'ArrowRight')) return;
    const li = stop.parentElement[e.key === 'ArrowLeft' ? 'previousElementSibling' : 'nextElementSibling'];
    if (li) { e.preventDefault(); li.querySelector('.stop').focus(); }
  });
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
    $('page-title').textContent=isSop?'SOPs & procedures':'Policy changes';
    document.title=(isSop?'SOPs & procedures':'Policy changes')+' · EPFO Circular Archive';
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
      el('ul',{},(inventory.sop_pending_sources||[]).map(p=>el('li',{},el('strong',{},p.title),' — '+p.reason+' ',sourceLink(p,null,'View reference ↗'))))));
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
