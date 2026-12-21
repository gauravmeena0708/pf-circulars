import json

from scripts import build_framework


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding='utf-8')


def test_counts_come_from_what_the_other_builders_wrote(tmp_path):
    write(tmp_path / 'data/search/catalog.json', {'documents': [{}, {}, {}]})
    write(tmp_path / 'data/policies/index.json', {'policies': [{'documents': [1, 2]}], 'sop_families': [1]})
    write(tmp_path / 'data/map/manifest.json', {'parts': [1, 2], 'links': {'links': 9, 'circulars': 4}})
    counts = build_framework.counts(tmp_path)
    assert counts['circulars'] == 3 and counts['collections'] == 1 and counts['sop_families'] == 1
    assert counts['manual_parts'] == 2 and counts['manual_links'] == 9
    assert counts['checked_relationships'] > 0  # read from the repository's policy_data


def test_views_not_built_leave_their_counts_out(tmp_path):
    counts = build_framework.counts(tmp_path)
    for key in ('circulars', 'provisions', 'division_policies', 'manual_parts'):
        assert key not in counts
    build_framework.build(tmp_path / 'data/framework.json', tmp_path)
    assert json.loads((tmp_path / 'data/framework.json').read_text())['schema_version'] == 1
