"""Where to send a reader, or a download, for a circular recorded on the retired site.

Stored data (the index, policy histories and their hashes) keeps URLs as originally recorded, usually
``https://www.epfindia.gov.in/site_docs/PDFs/Circulars/<year folder>/<file>.pdf``. Those addresses now return 404 on
both epfindia.gov.in and epfo.gov.in. ``pdf_links.json`` (written by ``scripts/resolve_pdf_links.py``) records, for
each one, the current official file that matched the old one: a path on the EPFO CDN, or a full address for a file that
only the site's own host serves. Links are rewritten only when shown or
fetched:

1. a recorded current file on the EPFO CDN or the site's own host;
2. otherwise, for a retired circular address, the Internet Archive copy (it may not exist);
3. otherwise, other old-site pages move to www.epfo.gov.in with the same path.

Other hosts (for example the pmvbry-cdn.epfindia.gov.in CDN itself) are left untouched. The Pages views apply the
same rule in ``archive/pdf-links.js`` from the same JSON file.
"""

import json
import re
from functools import lru_cache
from pathlib import Path

CURRENT_SITE = 'www.epfo.gov.in'
_OLD_SITE = re.compile(r'^(https?)://(?:www\.)?epfindia\.(?:gov\.in|nic\.in)(?=[/:?#]|$)', re.IGNORECASE)
_RETIRED_CIRCULAR = re.compile(
    r'^https?://(?:www\.)?(?:epfindia\.(?:gov\.in|nic\.in)|epfo\.gov\.in)/site_docs/PDFs/Circulars/(?P<path>[^?#]+)',
    re.IGNORECASE,
)
LINKS_FILE = Path(__file__).with_name('pdf_links.json')
ARCHIVE_VIEW = 'https://web.archive.org/web/'
# "id_" returns the archived bytes without the Archive's page around them; the timestamp picks the nearest capture.
ARCHIVE_RAW = 'https://web.archive.org/web/2024id_/'
LINK_FIELDS = ('english_pdf_link', 'hindi_pdf_link', 'source_pdf', 'source_url', 'original_source_url', 'url')


@lru_cache(maxsize=1)
def _links():
    try:
        data = json.loads(LINKS_FILE.read_bytes())
    except (OSError, ValueError):
        return '', {}
    return data.get('new_prefix', ''), data.get('links', {})


def _retired(url):
    """(current official url or None, original old-site url) for a retired circular address, else None."""
    match = _RETIRED_CIRCULAR.match(url)
    if not match:
        return None
    prefix, links = _links()
    moved = links.get(match['path'])
    original = 'https://www.epfindia.gov.in/site_docs/PDFs/Circulars/' + match['path']
    if moved and not moved.startswith('https://'):
        moved = prefix + moved
    return moved, original


def official_url(url):
    """The address to show a reader."""
    if not isinstance(url, str):
        return url
    url = url.strip()
    retired = _retired(url)
    if retired:
        current, original = retired
        return current or ARCHIVE_VIEW + original
    return _OLD_SITE.sub(lambda m: f'https://{CURRENT_SITE}', url, count=1)


def download_url(url):
    """The address to fetch the original bytes from (callers still check the recorded hash)."""
    if not isinstance(url, str):
        return url
    retired = _retired(url.strip())
    if retired:
        current, original = retired
        return current or ARCHIVE_RAW + original
    return official_url(url)


def is_archive_copy(url):
    return isinstance(url, str) and url.startswith('https://web.archive.org/')


def official_links(record):
    """Copy of a metadata dict with its link fields on the current site."""
    if not isinstance(record, dict):
        return record
    return {key: official_url(value) if key in LINK_FIELDS else value for key, value in record.items()}
