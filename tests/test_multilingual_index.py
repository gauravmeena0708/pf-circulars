import sqlite3
from contextlib import closing

import faiss
import numpy as np
import pytest

from epfo import config, retriever, vector_indexer
from scripts import rebuild_vectors


class FakeModel:
    def __init__(self):
        self.seen = []

    def get_sentence_embedding_dimension(self):
        return 4

    def encode(self, texts, **_kwargs):
        if isinstance(texts, str):
            self.seen.append(texts)
            return np.array([1, 0, 0, 0], dtype='float32')
        self.seen.extend(texts)
        return np.eye(4, dtype='float32')[[len(text) % 4 for text in texts]]


TEXTS = ['one', 'पेंशन का भुगतान', 'three and more']


def _saved(folder, texts=TEXTS):
    index = vector_indexer.create_empty_faiss_index(4)
    index.add_with_ids(np.eye(4, dtype='float32')[: len(texts)], np.arange(len(texts)))
    vector_indexer.save_faiss_index(index, list(texts), [{'n': n} for n in range(len(texts))], str(folder))
    return folder


def test_hindi_words_are_keywords_and_english_references_are_unchanged():
    assert retriever._tokenize_for_bm25('Para 26(6) WSU/2022/1') == ['para', '26(6)', 'wsu/2022/1']
    assert retriever._tokenize_for_bm25('पेंशन का भुगतान।') == ['पेंशन', 'का', 'भुगतान']


def test_questions_and_passages_carry_their_own_markers():
    model = FakeModel()
    vector_indexer.encode_normalized(model, ['text'])
    index = vector_indexer.create_empty_faiss_index(4)
    index.add_with_ids(np.eye(4, dtype='float32')[:1], np.arange(1))
    retriever.retrieve_relevant_chunks('question', index, ['text'], [{}], model, use_hybrid=False)
    assert model.seen == [config.EMBEDDING_PASSAGE_PREFIX + 'text', config.EMBEDDING_QUERY_PREFIX + 'question']


def test_an_index_made_with_another_model_is_refused(tmp_path, monkeypatch):
    _saved(tmp_path)
    assert vector_indexer.load_faiss_index(str(tmp_path))[1] == TEXTS
    monkeypatch.setattr(config, 'EMBEDDING_MODEL_NAME', 'another/model')
    with pytest.raises(ValueError, match='rebuild_vectors'):
        vector_indexer.load_faiss_index(str(tmp_path))


def test_an_index_without_a_recorded_model_counts_as_the_earlier_one(tmp_path):
    _saved(tmp_path)
    with closing(sqlite3.connect(tmp_path / 'faiss_index.passages.db')) as db, db:
        db.execute('drop table index_info')
    with pytest.raises(ValueError, match='all-MiniLM-L6-v2'):
        vector_indexer.require_current_model(tmp_path / 'faiss_index.passages.db')


def test_rebuild_keeps_the_passages_and_resumes(tmp_path):
    source, target = _saved(tmp_path / 'source'), tmp_path / 'target'
    first = FakeModel()
    assert rebuild_vectors.rebuild(source, target, first, part=2) == (3, 3)
    assert first.seen == [config.EMBEDDING_PASSAGE_PREFIX + text for text in TEXTS]
    stored = faiss.read_index(str(target / 'faiss_index.index'))
    assert np.array_equal(stored.index.reconstruct(1), np.eye(4)[len(config.EMBEDDING_PASSAGE_PREFIX + TEXTS[1]) % 4])
    second = FakeModel()
    rebuild_vectors.rebuild(source, target, second, part=2)
    assert second.seen == []


def test_rebuild_never_overwrites_its_input(tmp_path):
    with pytest.raises(ValueError, match='separate'):
        rebuild_vectors.rebuild(tmp_path, tmp_path)
