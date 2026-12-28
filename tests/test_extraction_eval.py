import json
from pathlib import Path

import pytest

from eval.extraction import sample, score

HERE = Path(sample.__file__).parent


@pytest.mark.parametrize(
    'a, b, n', [('kitten', 'sitting', 3), ('', 'abc', 3), ('same', 'same', 0), ('abc', 'xabcx', 2)]
)
def test_distance(a, b, n):
    assert score.distance(a, b) == n


def test_distance_agrees_with_the_textbook_method():
    import random

    rng = random.Random(1)
    for _ in range(200):
        a, b = (''.join(rng.choices('abc', k=rng.randrange(1, 80))) for _ in range(2))
        row = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            previous, row[0] = row[0], i
            for j, y in enumerate(b, 1):
                previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (x != y))
        assert score.distance(a, b) == row[-1]


def test_markdown_is_not_counted_as_an_error():
    assert score.normalise('## **Head** &amp; Office\n\n| a | b |\n|---|---|\n| 1 | 2 |') == 'Head & Office a b 1 2'


def test_table_rows_need_all_cells_in_order_on_one_line():
    table = [['1', 'Member name', '1'], ['2', 'Gender', '4']]
    assert score.rows_kept(table, '| 1 | Member name | 1 |\n| 2 | Gender |\n4') == 0.5


def test_sample_is_seeded_and_takes_a_document_once():
    candidates = {'a': [1, 2, 3, 4], 'b': [3, 4, 5]}
    chosen = sample.choose(candidates, 2, seed=7)
    assert chosen == sample.choose(candidates, 2, seed=7)
    assert len({doc for _, doc in chosen}) == 4


def test_every_reference_page_is_in_the_sample():
    pages = {(d['path'], p) for d in json.loads((HERE / 'sample.json').read_bytes())['documents'] for p in d['pages']}
    assert all((r['path'], r['page']) in pages for r in json.loads((HERE / 'reference.json').read_bytes()))


def test_retrieval_measures_count_pages_and_documents():
    from eval.extraction.retrieval import fuse, measures

    ranked = [('b', 1), ('a', 2), ('a', 2), ('a', 1)]
    found = measures(ranked, ('a', 1))
    assert not found['page_at_1'] and found['page_at_5'] and found['document_at_5'] and found['mrr'] == 1 / 3
    assert measures(ranked, ('c', 1))['ndcg_at_10'] == 0
    assert fuse([1, 2], [2, 3])[0] == 2
