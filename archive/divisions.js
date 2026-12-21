// Division register: which division keeps each policy, its first and latest circular, and how long since the latest.
// Data: data/divisions.json, written by scripts/build_division_register.py. Time since the latest circular is a
// prompt to check, never a finding that a rule is out of force; ended or replaced policies are never flagged.
'use strict';
(function () {
  const $ = id => document.getElementById(id);
  function el(tag, attrs = {}, ...children) {
    const node = document.createElement(tag);
    Object.entries(attrs).forEach(([k, v]) => { if (v != null && v !== false) node.setAttribute(k, String(v)); });
    children.flat(Infinity).filter(c => c != null && c !== false).forEach(c => node.append(c));
    return node;
  }
  const MONTHS = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
  const STATUS = {active:'Active',dormant:'No recent circular',ended:'Ended or replaced',routine:'Routine',other:'Not assessed'};
  const BANDS = [[10,'old'],[5,'aging'],[0,'fresh']];
  const SCALE = 20; // years shown by a full bar
  const state = {data:null,today:new Date()};

  // '2025-12-11', '2019-01' or '2019' as a readable date; the precision is kept.
  function show(point) {
    if (!point) return '—';
    const [y, m, d] = point.date.split('-');
    if (point.precision === 'year') return y;
    if (point.precision === 'month') return MONTHS[+m - 1] + ' ' + y;
    return (+d) + ' ' + MONTHS[+m - 1] + ' ' + y;
  }
  // Years since the latest circular. A bare year counts from its end, so the age is never overstated.
  function age(point, today) {
    if (!point) return null;
    const [y, m, d] = point.date.split('-').map(Number);
    const at = point.precision === 'year' ? new Date(y, 11, 31) : point.precision === 'month' ? new Date(y, m, 0) : new Date(y, m - 1, d);
    return Math.max(0, (today - at) / (365.25 * 86400000));
  }
  const band = (row, years) => row.status_kind === 'ended' || years == null ? 'ended' : BANDS.find(([min]) => years >= min)[1];
  const ageText = years => years == null ? '—' : years < 1 ? 'Under a year' : Math.floor(years) + (Math.floor(years) === 1 ? ' year' : ' years');
  // A standing rule that is still listed (not ended) and has a latest date: the rows the nudge counts.
  const counted = r => r.nature === 'rule' && r.status_kind !== 'ended' && r.latest;

  function readFilters() {
    const p = new URLSearchParams(location.search);
    $('query').value = p.get('q') || '';
    $('division').value = p.get('division') || '';
    $('kind').value = p.has('kind') ? p.get('kind') : 'rule';
    $('status').value = p.get('status') || '';
    $('sort').value = p.get('sort') || 'oldest';
  }
  function saveFilters() {
    const p = new URLSearchParams();
    if ($('query').value.trim()) p.set('q', $('query').value.trim());
    if ($('division').value) p.set('division', $('division').value);
    if ($('kind').value !== 'rule') p.set('kind', $('kind').value);
    if ($('status').value) p.set('status', $('status').value);
    if ($('sort').value !== 'oldest') p.set('sort', $('sort').value);
    const query = p.toString();
    history.replaceState(null, '', location.pathname + (query ? '?' + query : ''));
  }

  function stats(rows) {
    const all = rows.filter(r => r.nature === 'rule'), rules = all.filter(counted), today = state.today;
    const old = rules.filter(r => age(r.latest, today) >= 10).length;
    const aging = rules.filter(r => { const a = age(r.latest, today); return a >= 5 && a < 10; }).length;
    const box = $('stats');
    box.replaceChildren(
      el('span', {}, el('strong', {}, rows.length), 'policies'),
      el('span', {}, el('strong', {}, state.data.divisions.length), 'divisions'),
      el('span', {}, el('strong', {}, all.length), 'standing rules'),
      el('span', {class:'stat-old'}, el('strong', {}, old), 'with no circular for 10+ years'),
      el('span', {class:'stat-aging'}, el('strong', {}, aging), 'for 5 to 10 years'));
  }

  function profile(rules) {
    const counts = {fresh:0,aging:0,old:0};
    rules.forEach(r => { counts[band(r, age(r.latest, state.today))] += 1; });
    const total = rules.length || 1;
    return el('div', {class:'profile', role:'img', 'aria-label':counts.old + ' of ' + rules.length + ' with no circular for 10 or more years, ' + counts.aging + ' for 5 to 10 years'},
      ['old','aging','fresh'].filter(k => counts[k]).map(k => el('i', {class:'band ' + k, style:'width:' + (100 * counts[k] / total) + '%', title:counts[k] + ' ' + {old:'10+ years',aging:'5 to 10 years',fresh:'under 5 years'}[k]})));
  }

  function renderDivisions() {
    const rows = state.data.rows, selected = $('division').value;
    const body = state.data.divisions.map(d => {
      const own = rows.filter(r => r.division === d.id), rules = own.filter(counted);
      const ages = rules.map(r => age(r.latest, state.today));
      const oldest = rules.length ? rules[ages.indexOf(Math.max(...ages))] : null;
      const newest = own.filter(r => r.latest).sort((a, b) => b.latest.date.localeCompare(a.latest.date))[0];
      const old = ages.filter(a => a >= 10).length;
      return el('tr', {class:selected === d.id ? 'selected' : null},
        el('th', {scope:'row'}, el('button', {type:'button', class:'pick', 'data-division':d.id, 'aria-pressed':selected === d.id ? 'true' : 'false'}, d.name)),
        el('td', {class:'num'}, own.length),
        el('td', {class:'num'}, rules.length),
        el('td', {class:'num' + (old ? ' flag' : '')}, old || '—'),
        el('td', {}, oldest ? el('span', {}, el('span', {class:'muted'}, show(oldest.latest) + ' · '), oldest.topic) : el('span', {class:'muted'}, 'None listed')),
        el('td', {class:'nowrap'}, newest ? show(newest.latest) : '—'),
        el('td', {class:'profile-cell'}, rules.length ? profile(rules) : null));
    });
    $('divisions').replaceChildren(
      el('thead', {}, el('tr', {},
        el('th', {scope:'col'}, 'Division'),
        el('th', {scope:'col', class:'num'}, 'Policies'),
        el('th', {scope:'col', class:'num'}, 'Standing rules'),
        el('th', {scope:'col', class:'num'}, '10+ years'),
        el('th', {scope:'col'}, 'Rule with the oldest latest circular'),
        el('th', {scope:'col'}, 'Latest circular'),
        el('th', {scope:'col'}, 'Standing rules by time since latest circular'))),
      el('tbody', {}, body));
  }

  function matches(r) {
    const q = $('query').value.trim().toLowerCase();
    if ($('division').value && r.division !== $('division').value) return false;
    if ($('kind').value && r.nature !== $('kind').value) return false;
    if ($('status').value && r.status_kind !== $('status').value) return false;
    if (q && !(r.topic + ' ' + r.circulars + ' ' + r.status + ' ' + (r.unit || '')).toLowerCase().includes(q)) return false;
    return true;
  }
  function order(rows) {
    const names = new Map(state.data.divisions.map(d => [d.id, d.name]));
    const latest = r => r.latest ? r.latest.date : '';
    const sort = $('sort').value;
    return rows.sort((a, b) => {
      if (sort === 'division') return names.get(a.division).localeCompare(names.get(b.division)) || a.topic.localeCompare(b.topic);
      // Ended policies go last when ordering by age: they need no review.
      const endA = a.status_kind === 'ended', endB = b.status_kind === 'ended';
      if (sort === 'oldest' && endA !== endB) return endA ? 1 : -1;
      const c = latest(a).localeCompare(latest(b));
      return (sort === 'oldest' ? c : -c) || a.topic.localeCompare(b.topic);
    });
  }

  function row(r, i) {
    const division = state.data.divisions.find(d => d.id === r.division);
    const years = age(r.latest, state.today), b = band(r, years);
    const id = 'row-' + i;
    const detail = el('tr', {class:'detail', id, hidden:true},
      el('td', {colspan:6},
        el('dl', {},
          r.circulars ? [el('dt', {}, 'Circulars'), el('dd', {}, r.circulars)] : null,
          r.status ? [el('dt', {}, 'Status stated'), el('dd', {}, r.status)] : null,
          r.note ? [el('dt', {}, 'Evidence'), el('dd', {}, r.note)] : null),
        el('div', {class:'links'},
          r.collections.map(c => el('a', {href:'policies.html#' + encodeURIComponent(c.id)}, 'History: ' + c.label)),
          division.inventory ? el('a', {href:division.inventory, target:'_blank', rel:'noopener noreferrer'}, division.name + ' inventory ↗') : null)));
    const main = el('tr', {class:'item ' + b + (r.status_kind === 'ended' ? ' is-ended' : '')},
      el('th', {scope:'row'},
        el('button', {type:'button', class:'expand', 'aria-expanded':'false', 'aria-controls':id},
          el('span', {class:'topic'}, r.topic)),
        el('span', {class:'where'}, division.name + (r.unit ? ' · ' + r.unit : '') + (r.nature !== 'rule' ? ' · ' + natureLabel(r.nature) : ''))),
      el('td', {class:'nowrap'}, show(r.first)),
      el('td', {class:'nowrap'}, show(r.latest)),
      el('td', {class:'age'},
        el('span', {class:'age-text'}, r.status_kind === 'ended' ? 'Not counted' : ageText(years)),
        r.status_kind === 'ended' || years == null ? null : el('span', {class:'bar', 'aria-hidden':'true'}, el('i', {class:'band ' + b, style:'width:' + Math.min(100, 100 * years / SCALE) + '%'}))),
      el('td', {}, el('span', {class:'status ' + r.status_kind}, STATUS[r.status_kind] || STATUS.other)),
      el('td', {class:'links-cell'}, r.collections.length ? el('a', {href:'policies.html#' + encodeURIComponent(r.collections[0].id), title:r.collections[0].label}, 'History') : null));
    return [main, detail];
  }
  function natureLabel(id) {
    const n = (state.data.natures || []).find(x => x.id === id);
    return ({forwarded:'Forwarded order',routine:'Routine work',data_request:'Data request',dissemination:'Dissemination',communication:'Communication'})[id] || (n ? n.label : id);
  }

  function renderRows() {
    const rows = order(state.data.rows.filter(matches));
    $('rows').replaceChildren(
      el('thead', {}, el('tr', {},
        el('th', {scope:'col'}, 'Policy'),
        el('th', {scope:'col'}, 'First circular'),
        el('th', {scope:'col'}, 'Latest circular or change'),
        el('th', {scope:'col'}, 'Since latest'),
        el('th', {scope:'col'}, 'Status'),
        el('th', {scope:'col'}, el('span', {class:'visually-hidden'}, 'Curated history')))),
      el('tbody', {}, rows.map(row)));
    $('empty').hidden = rows.length > 0;
    const name = $('division').selectedOptions[0]?.textContent;
    const noun = $('kind').value === 'rule' ? ['standing rule', 'standing rules'] : ['policy', 'policies'];
    $('shown').textContent = rows.length + ' ' + noun[rows.length === 1 ? 0 : 1] + ($('division').value ? ' in ' + name : '');
  }
  function render() { renderDivisions(); renderRows(); saveFilters(); }

  async function init() {
    readFilters();
    try {
      const response = await fetch('data/divisions.json');
      if (!response.ok) throw new Error('HTTP ' + response.status);
      state.data = await response.json();
    } catch (error) {
      $('load-error').hidden = false;
      $('load-error').textContent = 'The register could not be loaded (' + error.message + ').';
      $('stats').replaceChildren();
      return;
    }
    const select = $('division');
    state.data.divisions.forEach(d => select.append(el('option', {value:d.id}, d.name)));
    readFilters();
    stats(state.data.rows);
    render();
    $('filters').addEventListener('input', render);
    $('filters').addEventListener('change', render);
    $('filters').addEventListener('submit', e => e.preventDefault());
    $('divisions').addEventListener('click', e => {
      const pick = e.target.closest('[data-division]');
      if (!pick) return;
      $('division').value = $('division').value === pick.dataset.division ? '' : pick.dataset.division;
      render();
      $('register').focus({preventScroll:true});
      $('register').scrollIntoView({behavior:window.matchMedia?.('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block:'start'});
    });
    $('rows').addEventListener('click', e => {
      const button = e.target.closest('.expand');
      if (!button) return;
      const open = button.getAttribute('aria-expanded') !== 'true';
      button.setAttribute('aria-expanded', String(open));
      $(button.getAttribute('aria-controls')).hidden = !open;
    });
  }
  window.DivisionRegister = {show, age, band};
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init); else init();
})();
