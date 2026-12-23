"""Write epfo/known_words.txt: the words of the indexed collection, most frequent first.

    python scripts/build_known_words.py

Used by epfo/spelling.py to tell a spelling mistake from an unusual but real word. Rerun after a
large addition to the index; a few new circulars make no difference.
"""

import re
import sqlite3
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE = ROOT / 'vector_store/data_index/faiss_index.passages.db'
OUTPUT = ROOT / 'epfo/known_words.txt'
# Rarer words are mostly text-recognition errors and personal names.
MIN_PASSAGES = 10


def count_words(texts):
    counts = Counter()
    for text in texts:
        counts.update(set(re.findall(r'(?<![a-z])[a-z]{4,24}(?![a-z])', text.lower())))
    return counts


def main():
    connection = sqlite3.connect(f'{DATABASE.as_uri()}?mode=ro', uri=True)
    try:
        counts = count_words(text for (text,) in connection.execute('SELECT text FROM passages'))
    finally:
        connection.close()
    words = sorted((w for w, n in counts.items() if n >= MIN_PASSAGES), key=lambda w: (-counts[w], w))
    OUTPUT.write_text('\n'.join(words) + '\n', encoding='utf-8', newline='\n')
    print(f'{len(words)} words written to {OUTPUT.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
