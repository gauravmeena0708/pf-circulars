import json
import sqlite3

import numpy as np
import pytest

from scripts import replace_hindi_readings as tool
from scripts import reread_poor_scans as reread

BASE = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/Y2017-2018/'
OLD = 'राजभाषा नीति के अनुसार सभी कार्यालयों में हिंदी का प्रयोग किया जाए और इसकी रिपोर्ट दिनांक 26.05.207 तक भेजी जाए ।'
NEW = OLD.replace('26.05.207', '26.05.2017')
KEY = ('circulars/y2017-2018/ol_1.pdf', 1)


def meta(page=1, name='OL_1.pdf', by='hindi_circulars'):
    return {'title': 'राजभाषा', 'source_pdf': BASE + name, 'page_number': page, 'total_pages': 2, 'added_by': by}


def test_only_the_passages_of_the_damaged_reading_are_replaced():
    texts = ['Other text', 'राजभाषा\n' + OLD, 'राजभाषा\nanother reading of the page', 'राजभाषा\n' + OLD]
    metadata = [{'title': 'x'}, meta(), meta(), meta(by='statutes')]
    removed, added, report = tool.plan(texts, metadata, {KEY: 'पत्र\n' + OLD}, {KEY: (NEW, 90, 20)})
    assert removed == {1}
    assert added == [('राजभाषा\n' + NEW, metadata[1])]
    assert report['pages_replaced'] == 1


@pytest.mark.parametrize(
    'second, reason',
    [
        ({}, 'pages_kept_not_read_again'),
        ({KEY: (NEW, 40, 20)}, 'pages_kept_poor_second_reading'),
        ({KEY: ('राजभाषा नीति के अनुसार', 90, 20)}, 'pages_kept_fewer_words'),
    ],
)
def test_a_page_without_a_better_reading_keeps_its_passages(second, reason):
    removed, added, report = tool.plan(['राजभाषा\n' + OLD], [meta()], {KEY: OLD}, second)
    assert (removed, added, report[reason]) == (set(), [], 1)


def test_an_english_page_is_not_held_back_for_smudges_first_read_as_hindi():
    old = (
        'संगम हे The undersigned is directed to say that the revised rates are effective from द.7.207व and are to be paid'
    )
    new = old.replace('संगम हे ', '').replace('द.7.207व', '1.1.2014')
    removed, added, _ = tool.plan(['Rates\n' + old], [meta()], {KEY: old}, {KEY: (new, 90, 20)})
    assert removed == {0} and '1.1.2014' in added[0][0]


def test_the_new_index_keeps_every_other_passage_and_vector(tmp_path):
    faiss = pytest.importorskip('faiss')
    from epfo.vector_indexer import save_faiss_index

    vectors = np.eye(4, dtype='float32')[:3]
    index = faiss.IndexIDMap(faiss.IndexFlatIP(4))
    index.add_with_ids(vectors, np.arange(3))
    texts, metadata = ['first', 'damaged', 'third'], [{'n': 0}, {'n': 1}, {'n': 2}]
    save_faiss_index(index, texts, metadata, str(tmp_path / 'old'))
    new = np.eye(4, dtype='float32')[3:]
    counts = tool.build(
        tmp_path / 'old', tmp_path / 'new', texts, metadata, {1}, [('repaired', {'n': 1})], lambda part: new
    )
    assert counts == (3, 3)
    with sqlite3.connect(tmp_path / 'new/faiss_index.passages.db') as db:
        rows = db.execute('select id, text, metadata from passages order by id').fetchall()
    assert [(i, t, json.loads(m)['n']) for i, t, m in rows] == [(0, 'first', 0), (1, 'third', 2), (2, 'repaired', 1)]
    saved = faiss.read_index(str(tmp_path / 'new/faiss_index.index'))
    assert saved.search(vectors[2:], 1)[1].tolist() == [[1]]
    with pytest.raises(ValueError, match='separate'):
        tool.build(tmp_path / 'old', tmp_path / 'old', texts, metadata, {1}, [], lambda part: new)


def test_hindi_pages_puts_indexed_circulars_first(tmp_path):
    with sqlite3.connect(tmp_path / 'idx.sqlite') as db:
        db.execute('create table documents (id integer, rel_path text)')
        db.execute('create table pages (doc_id text, page_no text, method text, conf real)')
        db.executemany('insert into documents values (?,?)', [(1, 'Circulars/A.pdf'), (2, 'Circulars/B.pdf')])
        db.executemany(
            'insert into pages values (?,?,?,?)',
            [('1', '1', 'ocr_hin_eng', 90), ('1', '2', 'text', None), ('2', '1', 'ocr_hin_eng', 80)],
        )
    jobs = reread.hindi_pages(tmp_path / 'idx.sqlite', {'circulars/b.pdf'})
    assert [(path, page) for _, path, page, _ in jobs] == [('Circulars/B.pdf', 1), ('Circulars/A.pdf', 1)]
