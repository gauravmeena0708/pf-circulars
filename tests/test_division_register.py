import json

from scripts import build_division_register as reg


def test_dates_keep_their_precision():
    found = reg.found_dates('2019-01-08 order; revised **11 Dec 2025**; cited Jul 2021; dated 03.04.2014')
    assert ('2019-01-08', 'day') in found and ('2025-12-11', 'day') in found
    assert ('2021-07-01', 'month') in found and ('2014-04-03', 'day') in found
    # A day-month-year date is not counted again as a month-year date.
    assert ('2025-12-01', 'month') not in found


def test_a_precise_date_beats_a_bare_year_in_the_same_year():
    first, latest = reg.bounds(['2019-01-08 specification; 2025-12-11 revised'], [2019, 2025])
    assert first == {'date': '2019-01-08', 'precision': 'day'}
    assert latest == {'date': '2025-12-11', 'precision': 'day'}


def test_a_span_alone_gives_years():
    assert reg.bounds(['no dates here'], [2008, 2019]) == (
        {'date': '2008', 'precision': 'year'},
        {'date': '2019', 'precision': 'year'},
    )
    assert reg.bounds([''], None) == (None, None)


def test_a_later_year_in_the_span_wins_over_an_earlier_exact_date():
    _, latest = reg.bounds(['2015-06-23 order'], [2008, 2020])
    assert latest == {'date': '2020', 'precision': 'year'}


def test_register_reads_each_column_layout_and_names_sub_units():
    catalogue = {
        'natures': [],
        'divisions': [
            {
                'id': 'information_services',
                'name': 'Information Services',
                'source_file': 'docs/division_policies/information_services.md',
                'sections': [
                    {
                        'heading': '',
                        'columns': ['#', 'Policy / topic', 'Key circulars', 'Status', 'Evidence'],
                        'rows': [
                            {
                                'cells': ['1', '**Laptops**', '2019-01-08 norms', 'Active: 11 Dec 2025', 'quote'],
                                'status_kind': 'active',
                                'nature': 'rule',
                                'collections': ['is_hardware_norms'],
                                'span': [2019, 2025],
                            }
                        ],
                    }
                ],
            },
            {
                'id': 'other_divisions',
                'name': 'Other divisions',
                'sections': [
                    {
                        'heading': 'Legal (70 circulars, 2015-2026)',
                        'columns': ['Policy / topic', 'Span', 'Status'],
                        'rows': [{'cells': ['Legal cases', '2015-2026', 'No recent'], 'span': [2015, 2026]}],
                    }
                ],
            },
        ],
    }
    data = reg.register(catalogue, {'is_hardware_norms': 'IT hardware'})
    first, second = data['rows']
    assert first['topic'] == 'Laptops' and first['status'] == 'Active: 11 Dec 2025' and first['note'] == 'quote'
    assert first['latest'] == {'date': '2025-12-11', 'precision': 'day'}
    assert first['collections'] == [{'id': 'is_hardware_norms', 'label': 'IT hardware'}]
    assert data['divisions'][0]['inventory'].endswith('docs/division_policies/information_services.md')
    assert second['unit'] == 'Legal' and second['nature'] == 'other' and second['status_kind'] == 'other'
    assert data['divisions'][1]['inventory'] is None


def test_the_shipped_catalogue_gives_every_policy_a_latest_date(tmp_path):
    data = reg.build(tmp_path / 'divisions.json')
    assert json.loads((tmp_path / 'divisions.json').read_text(encoding='utf-8')) == data
    assert len(data['rows']) > 100 and all(r['latest'] for r in data['rows'])
    assert all(r['first']['date'] <= r['latest']['date'] for r in data['rows'])
    known = {d['id'] for d in data['divisions']}
    assert all(r['division'] in known for r in data['rows'])
