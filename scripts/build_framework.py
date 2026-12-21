"""Counts for the Pages "How the rules fit together" page, written to data/framework.json during the Pages build.

Runs inside _site after the other builders, so it reads what they wrote. Files that belong to views not yet built
(the provision lookup, the division register) are optional: their counts are left out and the page hides them.
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(path):
    path = Path(path)
    return json.loads(path.read_bytes()) if path.exists() else None


def counts(site, root=ROOT):
    site = Path(site)
    out = {}
    catalogue = _read(site / 'data/search/catalog.json')
    if catalogue:
        out['circulars'] = len(catalogue.get('documents', []))
    policies = _read(site / 'data/policies/index.json')
    if policies:
        out['collections'] = len(policies.get('policies', []))
        out['collection_documents'] = sum(len(p.get('documents', [])) for p in policies['policies'])
        out['sop_families'] = len(policies.get('sop_families', []))
    checked = 0
    for path in sorted((root / 'policy_data').glob('*/policy.json')):
        relationships = json.loads(path.read_bytes()).get('relationships', [])
        checked += sum(r.get('verification') == 'source_checked' for r in relationships)
    out['checked_relationships'] = checked
    manual = _read(site / 'data/map/manifest.json')
    if manual:
        out['manual_parts'] = len(manual.get('parts', []))
        out['manual_links'] = (manual.get('links') or {}).get('links')
        out['manual_circulars'] = (manual.get('links') or {}).get('circulars')
    provisions = _read(site / 'data/provisions.json')
    if provisions:
        out['provisions'] = len(provisions['provisions'])
        out['provision_citations'] = sum(len(p['citations']) for p in provisions['provisions'])
    divisions = _read(site / 'data/divisions.json')
    if divisions:
        out['division_policies'] = len(divisions['rows'])
        out['divisions'] = len(divisions['divisions'])
    return {k: v for k, v in out.items() if v is not None}


def build(output, site='.'):
    data = {'schema_version': 1, 'counts': counts(site)}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(json.dumps(data, separators=(',', ':')), encoding='utf-8')
    return data
