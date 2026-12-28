"""Does better extraction find the right circular and page? Same embeddings, same ranking, only the text changes.

    python -m eval.extraction.retrieval --runs <dir> --chunks <dir>/chunks.jsonl --out eval/extraction/retrieval.json

The pilot pages of one setup compete with the same random passages of the live index (pilot files left out). Ranking is
the project's own mix: multilingual E5 and BM25, joined by reciprocal rank. The index itself is only read.
"""

import argparse
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parents[1]
SETUPS = ('existing', 'reread', 'default', 'tesseract_full', 'tesseract_auto')
K = 60  # reciprocal rank fusion
DEPTH = 40


def measures(ranked, relevant):
    """Scores of one question. ``ranked`` holds (path, page) of the passages, best first."""
    pages = list(dict.fromkeys(ranked))
    documents = list(dict.fromkeys(path for path, _ in ranked))
    page_rank = pages.index(relevant) + 1 if relevant in pages else None
    document_rank = documents.index(relevant[0]) + 1 if relevant[0] in documents else None
    return {
        'page_at_1': page_rank == 1,
        'page_at_5': bool(page_rank and page_rank <= 5),
        'document_at_5': bool(document_rank and document_rank <= 5),
        'mrr': 1 / page_rank if page_rank and page_rank <= 10 else 0,
        'ndcg_at_10': 1 / math.log2(page_rank + 1) if page_rank and page_rank <= 10 else 0,
    }


def fuse(*rankings):
    scores = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, 1):
            scores[item] = scores.get(item, 0) + 1 / (K + rank)
    return sorted(scores, key=lambda i: (-scores[i], i))


def main(argv=None):
    import faiss
    import numpy as np
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from rank_bm25 import BM25Okapi
    from sentence_transformers import SentenceTransformer

    from epfo import config
    from epfo.retriever import _tokenize_for_bm25
    from epfo.vector_indexer import encode_normalized
    from eval.extraction.score import normalise
    from scripts.audit_corpus import read_only

    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--runs', type=Path, required=True)
    parser.add_argument('--chunks', type=Path, help='output of chunk_docling.py')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--distractors', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=7)
    args = parser.parse_args(argv)
    documents = json.loads((HERE / 'sample.json').read_bytes())['documents']
    paths = {d['doc_id']: d['path'] for d in documents}
    questions = []
    for kind, question, path, page in json.loads((HERE / 'questions.json').read_bytes()):
        path = path if path.startswith('Acts') else 'Circulars/' + path
        assert any(d['path'] == path and page in d['pages'] for d in documents), (path, page)
        questions.append((kind, question, (path, page)))

    index_dir = ROOT / 'vector_store/data_index'
    names = {p.rsplit('/', 1)[-1].casefold() for p in paths.values()}
    db = read_only(index_dir / 'faiss_index.passages.db')
    ids = [
        i
        for i, name in db.execute("select id, json_extract(metadata, '$.source_pdf_original_filename') from passages")
        if (name or '').casefold() not in names
    ]
    ids = sorted(random.Random(args.seed).sample(ids, args.distractors))
    wanted = set(ids)
    texts = {i: t for i, t in db.execute('select id, text from passages') if i in wanted}
    whole = faiss.read_index(str(index_dir / 'faiss_index.index'))  # an id map around a flat index
    index = faiss.downcast_index(faiss.downcast_index(whole).index)
    other_vectors = np.stack([index.reconstruct(i) for i in ids])
    del index, whole
    other_tokens = [_tokenize_for_bm25(texts[i]) for i in ids]

    model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device='cpu')
    asked = model.encode([config.EMBEDDING_QUERY_PREFIX + q for _, q, _ in questions], normalize_embeddings=True)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)  # as import_pf_circular_index.py

    variants = {}
    for setup in SETUPS:
        rows = [json.loads(line) for line in (args.runs / f'{setup}.jsonl').read_text(encoding='utf8').splitlines()]
        variants[setup] = [
            ((r['path'], r['page']), c)
            for r in rows
            if r['path'] in paths.values()
            for c in splitter.split_text(r.get('text', '') if setup in ('existing', 'reread') else plain(r, normalise))
        ]
    if args.chunks:
        rows = [json.loads(line) for line in args.chunks.read_text(encoding='utf8').splitlines()]
        variants['tesseract_auto_structured'] = [
            ((paths[r['doc_id']], r['page']), r['text']) for r in rows if r['doc_id'] in paths
        ]
    results = {}
    for name, passages in variants.items():
        vectors = np.vstack([encode_normalized(model, [t for _, t in passages], batch_size=32), other_vectors])
        bm25 = BM25Okapi([_tokenize_for_bm25(t) for _, t in passages] + other_tokens)
        owners = [owner for owner, _ in passages] + [(f'index passage {i}', 0) for i in ids]
        per_question = []
        for (kind, question, relevant), vector in zip(questions, asked):
            dense = np.argsort(-(vectors @ vector))[:DEPTH].tolist()
            sparse = np.argsort(-bm25.get_scores(_tokenize_for_bm25(question)))[:DEPTH].tolist()
            ranked = [owners[i] for i in fuse(dense, sparse)]
            per_question.append({'kind': kind, 'question': question, **measures(ranked, relevant)})
        results[name] = {
            'passages': len(passages),
            **{
                m: round(sum(q[m] for q in per_question) / len(per_question), 3)
                for m in ('page_at_1', 'page_at_5', 'document_at_5', 'mrr', 'ndcg_at_10')
            },
            'page_at_5_by_kind': {
                k: f'{sum(q["page_at_5"] for q in per_question if q["kind"] == k)}/{sum(q["kind"] == k for q in per_question)}'
                for k in sorted({q['kind'] for q in per_question})
            },
            'missed': [q['question'] for q in per_question if not q['page_at_5']],
        }
        print(name, {k: v for k, v in results[name].items() if k != 'missed'}, flush=True)
    summary = {'questions': len(questions), 'distractors': len(ids), 'setups': results}
    args.out.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n')


def plain(row, normalise):
    """Docling's Markdown without its signs, keeping the lines, so that only the reading differs."""
    return '\n'.join(filter(None, (normalise(line) for line in row.get('text', '').splitlines())))


if __name__ == '__main__':
    main()
