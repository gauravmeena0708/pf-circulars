"""Suggest a corrected question when a word is a near miss of a word the circulars use.

``known_words.txt`` lists the words of the indexed collection, most frequent first (written by
``scripts/build_known_words.py``). A word on that list is never changed, so "operative" does not
become "inoperative". Works without the search index or any model.
"""

import re
from functools import lru_cache
from pathlib import Path

from epfo.policy_registry import registered_policies, select_policy

WORDS_PATH = Path(__file__).with_name('known_words.txt')
# Only words this common in the collection are offered as corrections.
FREQUENT = 2500
MIN_LENGTH = 5
_WORD = re.compile(r"(?<![\w@./-])[A-Za-z]+(?:-[A-Za-z]+)*(?![\w@/-]|\.\w)")


@lru_cache(maxsize=1)
def _vocabulary():
    """All known words, and the possible corrections: topic words first, then by frequency."""
    ranked = WORDS_PATH.read_text(encoding='utf-8').split()
    known = set(ranked)
    labels = ' '.join(f'{p.label} {p.scope}' for p in registered_policies()).lower()
    topics = {w for w in re.findall(r'[a-z]+', labels) if len(w) >= MIN_LENGTH and w in known}
    rank = {w: i for i, w in enumerate(ranked[:FREQUENT]) if len(w) >= MIN_LENGTH}
    rank.update({w: -1 for w in topics})
    return known, topics, rank


def _distance(a, b, limit):
    """Edits between two words (a swap of neighbouring letters counts once), or limit + 1."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    before, row = None, list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            cost = min(previous[j] + 1, row[j - 1] + 1, previous[j - 1] + (x != y))
            if before and i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                cost = min(cost, before[j - 2] + 1)
            row.append(cost)
        if min(row) > limit:
            return limit + 1
        before = previous
    return row[-1]


def _is_known(word, known):
    """Whether the word, or the word without a common ending, is in the collection."""
    stems = (word, *(word.removesuffix(end) + tail for end in ('s', 'es', 'd', 'ed', 'ing') for tail in ('', 'e')))
    return any(stem in known for stem in stems)


def _correct(word):
    known, topics, rank = _vocabulary()
    lower = word.lower()
    if '-' in lower:
        joined = lower.replace('-', '')
        return joined if joined in topics else None
    # Abbreviations and short words have too many neighbours to guess.
    if len(lower) < MIN_LENGTH or _is_known(lower, known) or (word.isupper() and len(word) < 6):
        return None
    limit = 1 if len(lower) < 8 else 2
    best = min(
        ((_distance(lower, w, limit), rank[w], w) for w in rank if w[0] == lower[0]),
        default=(limit + 1, 0, None),
    )
    return best[2] if best[0] <= limit else None


def suggest(question):
    """The question with near-miss words corrected, or None when there is nothing to suggest."""
    words = _WORD.findall(question)
    known = _vocabulary()[0]
    unknown = [w for w in words if len(w) >= MIN_LENGTH and '-' not in w and not _is_known(w.lower(), known)]
    # Mostly unknown words mean another language or a list of names, not spelling mistakes.
    if len(unknown) > 1 and len(unknown) * 2 > len(words):
        return None

    def replace(match):
        word = match[0]
        fixed = _correct(word)
        if not fixed:
            return word
        return fixed.upper() if word.isupper() else fixed.capitalize() if word[0].isupper() else fixed

    corrected = _WORD.sub(replace, question)
    return corrected if corrected != question else None


def finds_topic(question, suggestion):
    """Whether only the corrected wording matches a curated policy."""
    return bool(suggestion) and select_policy(question) is None and select_policy(suggestion) is not None
