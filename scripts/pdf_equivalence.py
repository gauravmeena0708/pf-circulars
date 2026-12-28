"""Decide whether two PDFs with different bytes are the same circular.

A picture comparison alone is not enough: two yearly circulars on one letterhead differ by a few digits. Two files are
equivalent only when, page by page, all of these hold:

* the page counts agree;
* each page has enough text on both sides, read the same way (text layer on both, or OCR on both);
* every date, amount, number, statutory reference, negation and "shall/may/must" is the same, in the same order;
* the remaining words agree almost completely;
* no small area of the rendered pages differs.

Anything less, however similar it looks, stays a candidate for a person to check.
"""

import re
import unicodedata
from difflib import SequenceMatcher

DPI = 150
TILE = 24  # pixels at 150 dpi: about one or two typed digits
TILE_LIMIT = 40.0  # mean grey difference (0-255) within one tile that counts as a visible change
MIN_WORDS = 40  # fewer words on a page prove nothing
WORDS_AGREE = 0.98

CRITICAL = re.compile(
    r"""
    \d[\d.,/:()-]*\d | \d                                   # dates, amounts, numbers, paragraph and rule numbers
    | \b(?:para(?:graph)?|section|sec|rule|regulation|article|clause|schedule|form)\b
    | \b(?:not|no|nor|never|without|except|unless|provided|shall|may|must|should|cannot)\b
    | \b(?:january|february|march|april|june|july|august|september|october|november|december)\b
    | नहीं | बिना | सिवाय | धारा | पैरा | नियम
    """,
    re.I | re.X,
)
DEVANAGARI_DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')


def plain(text):
    return unicodedata.normalize('NFKC', text or '').translate(DEVANAGARI_DIGITS).casefold()


def critical_tokens(text):
    """Dates, amounts, references and words that carry legal effect, in reading order."""
    return [re.sub(r'[.,:)(-]+$', '', t) for t in CRITICAL.findall(plain(text))]


def words(text):
    return re.findall(r'\w+', plain(text))


def compare_text(first, second):
    """Reasons why two readings of a page do not prove the same content; empty when they do."""
    a, b = words(first), words(second)
    if min(len(a), len(b)) < MIN_WORDS:
        return ['too little text to prove it']
    reasons = []
    x, y = critical_tokens(first), critical_tokens(second)
    if x != y:
        changed = [
            f'{" ".join(x[i1:i2]) or "-"} > {" ".join(y[j1:j2]) or "-"}'
            for op, i1, i2, j1, j2 in SequenceMatcher(None, x, y, autojunk=False).get_opcodes()
            if op != 'equal'
        ]
        reasons.append('numbers or operative words differ: ' + '; '.join(changed[:5]))
    ratio = SequenceMatcher(None, a, b, autojunk=False).ratio()
    if ratio < WORDS_AGREE:
        reasons.append(f'words agree only {ratio:.1%}')
    return reasons


def page_grey(page, size=None):
    """The page as a grey array at 150 dpi, or at the given (width, height) in pixels."""
    import numpy as np
    import pymupdf

    width, height = size or (round(page.rect.width * DPI / 72), round(page.rect.height * DPI / 72))
    matrix = pymupdf.Matrix(width / page.rect.width, height / page.rect.height)
    pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csGRAY, alpha=False)
    return np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.stride)[:, : pix.width].astype(float)


def largest_tile_difference(a, b):
    """The biggest mean grey difference in any tile of two page pictures."""
    import numpy as np

    rows, columns = (min(x, y) // TILE for x, y in zip(a.shape, b.shape))
    if not rows or not columns:
        return 255.0
    difference = np.abs(a[: rows * TILE, : columns * TILE] - b[: rows * TILE, : columns * TILE])
    return float(difference.reshape(rows, TILE, columns, TILE).mean(axis=(1, 3)).max())


def compare_pdfs(first, second, ocr, max_pages=60):
    """{'equivalent': bool, 'looks_alike': bool, 'reasons': [...]} for two PDF files given as paths.

    ``ocr(path, page number)`` reads a scanned page. It is called for both files or for neither, so that a text layer
    is never compared with an OCR reading.
    """
    import pymupdf

    reasons, alike = [], True
    try:
        with pymupdf.open(first) as one, pymupdf.open(second) as two:
            if len(one) != len(two):
                return {'equivalent': False, 'looks_alike': False, 'reasons': [f'{len(one)} and {len(two)} pages']}
            if not len(one) or len(one) > max_pages:
                return {'equivalent': False, 'looks_alike': False, 'reasons': [f'{len(one)} pages: not compared']}
            for number, (a, b) in enumerate(zip(one, two), 1):
                grey = page_grey(a)
                difference = largest_tile_difference(grey, page_grey(b, (grey.shape[1], grey.shape[0])))
                if difference > TILE_LIMIT:
                    alike = False
                    reasons.append(f'page {number}: a visible difference ({difference:.0f} grey levels)')
                texts = a.get_text(), b.get_text()
                if min(len(words(t)) for t in texts) < MIN_WORDS:
                    texts = ocr(first, number), ocr(second, number)
                reasons += [f'page {number}: {reason}' for reason in compare_text(*texts)]
    except Exception as error:  # a damaged file proves nothing
        return {'equivalent': False, 'looks_alike': False, 'reasons': [f'could not compare: {error!r}'[:200]]}
    return {'equivalent': not reasons, 'looks_alike': alike, 'reasons': reasons[:12]}
