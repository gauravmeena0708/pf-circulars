"""Make every vector of the search index again, after EMBEDDING_MODEL_NAME changes in epfo/config.py.

    python scripts/rebuild_vectors.py --output-dir <folder outside the repo>

The passages keep their text, metadata and order; only the vectors and the keyword cache are new.
It takes a couple of hours on a desktop processor and continues where it stopped when run again
with the same folder. Copy the three staged files over vector_store/data_index/ after checking them.
"""

import argparse
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def rebuild(index_dir, output_dir, model=None, part=2048):
    import faiss
    import numpy as np

    from epfo import config
    from epfo.vector_indexer import create_empty_faiss_index, encode_normalized, save_faiss_index
    from scripts.index_new_circulars import check_index

    index_dir, output_dir = Path(index_dir), Path(output_dir)
    if index_dir.resolve() == output_dir.resolve():
        raise ValueError('Use a separate output directory and check it before publishing')
    original = index_dir / 'faiss_index.passages.db'
    with closing(sqlite3.connect(f'file:{original.as_posix()}?mode=ro', uri=True)) as db:
        rows = db.execute('select text, metadata from passages order by id').fetchall()
    texts = [text for text, _ in rows]
    if model is None:
        import torch
        from sentence_transformers import SentenceTransformer

        torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
        model = SentenceTransformer(config.EMBEDDING_MODEL_NAME, device=config.EMBEDDING_DEVICE)
    parts = output_dir / 'parts'
    parts.mkdir(parents=True, exist_ok=True)
    index = create_empty_faiss_index(model.get_sentence_embedding_dimension())
    for start in range(0, len(texts), part):
        chunk = texts[start : start + part]
        # The name covers the model and the text, so a changed input never reuses an old part.
        key = hashlib.sha256('\0'.join([config.EMBEDDING_MODEL_NAME, *chunk]).encode('utf-8', 'replace')).hexdigest()
        saved = parts / f'{start:07d}-{key[:16]}.npy'
        if not saved.exists():
            vectors = np.asarray(
                encode_normalized(model, chunk, batch_size=32, show_progress_bar=False), dtype='float32'
            )
            np.save(saved.with_suffix('.tmp.npy'), vectors)
            os.replace(saved.with_suffix('.tmp.npy'), saved)
            print(f'Embedded {start + len(chunk)}/{len(texts)}', flush=True)
        vectors = np.load(saved)
        if vectors.shape != (len(chunk), index.d) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
            raise ValueError(f'{saved.name} is damaged; delete it and run again')
        index.add_with_ids(vectors, np.arange(start, start + len(chunk), dtype='int64'))
    save_faiss_index(index, texts, [json.loads(raw) for _, raw in rows], str(output_dir))
    stored = faiss.read_index(str(output_dir / 'faiss_index.index'))
    if not np.array_equal(faiss.vector_to_array(stored.id_map), np.arange(len(texts))):
        raise ValueError('The vector ids do not match the passage ids')
    return check_index(output_dir, original)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--index-dir', type=Path, default=ROOT / 'vector_store/data_index')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    before, after = rebuild(args.index_dir, args.output_dir)
    print(f'{before} passages before, {after} after; text and metadata unchanged')
    return 0


if __name__ == '__main__':
    sys.exit(main())
