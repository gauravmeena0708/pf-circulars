"""Keep a copy of every PDF this project uses in the local mirror (OFFLINE_INDEX_ROOT).

"Used" means a PDF address in the search index (passages.db), the circular catalogue (circular-data.json), a
curated policy source, or scripts/index_statutes.py. For each one the mirror is searched, in order:

1. Acts_Schemes_Manuals/index.csv, which records each file's source address and SHA-256;
2. the same path, for the retired site's /site_docs/PDFs/... addresses (the mirror keeps that layout);
3. a file with the same name, accepted only when its SHA-256 matches the recorded one, or (no hash recorded)
   when its size matches the file the current site serves.

Anything not found is copied from a hash-checked local original (policy_data/*/pdfs, the original-PDF cache) or
downloaded: from the current EPFO CDN file recorded in epfo/pdf_links.json, from the address
itself, or else from the Internet Archive copy. A download must be a PDF and, where a SHA-256 is recorded, match
it. Files are only added, never replaced: retired-site circulars go to their old path, everything else to
Other_Sources/<host>/<path>. The result for every address is written to pf-circulars-sources.csv in the mirror.

    python -m scripts.sync_offline_pdfs --check     # report only
    python -m scripts.sync_offline_pdfs             # also download what is missing

Afterwards, `python -m scripts.offline_index scan` adds the new files to the offline index, and
scripts/make_searchable_copy.py gives them a text layer in the searchable copy.
"""

import argparse
import csv
import hashlib
import json
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
PASSAGES = ROOT / 'vector_store/data_index/faiss_index.passages.db'
RETIRED = re.compile(r'^https?://(?:www\.)?(?:epfindia|epfo)\.gov\.in/site_docs/PDFs/(?P<path>[^?#]+)', re.I)
ARCHIVE_RAW = 'https://web.archive.org/web/2024id_/'
REPORT = 'pf-circulars-sources.csv'
HEADERS = {'User-Agent': 'Mozilla/5.0 (offline mirror check)', 'Accept': 'application/pdf,*/*'}
LINK_FIELDS = ('english_pdf_link', 'hindi_pdf_link', 'source_pdf', 'source_url', 'original_source_url')


def name_key(name):
    """File name with the catalogue's damaged spaces repaired: '2nd 20Phase.pdf' and '2nd Phase.pdf' agree."""
    name = unquote(name).lower().replace('%20', ' ')
    name = re.sub(r'(?<=\S) 20(?=\S)|^ 20', ' ', name)
    return re.sub(r'\s+', ' ', name).strip()


def title_key(name):
    """Letters only, without a trailing date: 'Audit_Manual_08Dec2023.pdf' and 'Audit_Manual.pdf' agree."""
    stem = re.sub(r'\.pdf$', '', name.lower())
    stem = re.sub(r'[_ -]?\d{1,2}[a-z]{3}\d{4}$', '', stem)
    return re.sub(r'[^a-z]', '', stem)


def clean(url):
    return url.strip().split('#', 1)[0] if isinstance(url, str) else ''


def is_pdf_url(url):
    return url.lower().startswith('http') and urlsplit(url).path.lower().endswith('.pdf')


def used_pdfs(root=ROOT):
    """{url: {'uses': set, 'sha256': str | None}} for every PDF address the project uses."""
    used = defaultdict(lambda: {'uses': set(), 'sha256': None})

    def add(url, use, sha256=None):
        url = clean(url)
        if not is_pdf_url(url):
            return
        used[url]['uses'].add(use)
        if sha256 and not used[url]['sha256']:
            used[url]['sha256'] = sha256.lower()

    passages = root / PASSAGES.relative_to(ROOT)
    if passages.exists():
        db = sqlite3.connect(f'file:{passages.as_posix()}?mode=ro', uri=True)
        for (meta,) in db.execute('select metadata from passages'):
            meta = json.loads(meta)
            for field in LINK_FIELDS:
                # The recorded hash belongs to the file that was read, which is the source_url when there is one.
                add(meta.get(field), 'index', meta.get('pdf_sha256') if field == 'source_url' else None)
        db.close()
    for record in json.loads((root / 'circular-data.json').read_bytes()):
        for field in ('english_pdf_link', 'hindi_pdf_link'):
            add(record.get(field), 'catalogue')
    for path in sorted((root / 'policy_data').glob('*/sources/*.json')):
        source = json.loads(path.read_bytes())
        # A compiled copy's hash is the compilation's (compiled_from), not the circular's own file.
        add(source.get('source_url'), 'policy', None if source.get('compiled_copy') else source.get('pdf_sha256'))
    try:
        from scripts.index_statutes import SOURCES

        for source in SOURCES:
            add(source.get('url'), 'statute', source.get('sha256'))
    except ImportError:
        pass
    return dict(used)


class Mirror:
    def __init__(self, root):
        self.root = Path(root)
        self.by_name = defaultdict(list)
        self.by_key = defaultdict(list)
        self.by_title = defaultdict(list)
        self.paths = set()
        for folder, _, files in os.walk(self.root):
            if '_offline_index' in folder:
                continue
            for name in files:
                if name.lower().endswith('.pdf'):
                    rel = Path(folder, name).relative_to(self.root).as_posix()
                    self.paths.add(rel.lower())
                    self.by_name[name.lower()].append(rel)
                    self.by_key[name_key(name)].append(rel)
                    if rel.startswith('Acts_Schemes_Manuals/'):
                        self.by_title[title_key(name)].append(rel)
        self.by_source = {}
        listing = self.root / 'Acts_Schemes_Manuals/index.csv'
        if listing.exists():
            with listing.open(encoding='utf-8-sig', newline='') as f:
                for row in csv.DictReader(f):
                    if row.get('File') and row.get('Source'):
                        rel = f'Acts_Schemes_Manuals/{row["Folder"]}/{row["File"]}'.replace('\\', '/')
                        if (self.root / rel).is_file():
                            self.by_source[clean(row['Source'])] = rel
        self._sha = {}

    def sha256(self, rel):
        if rel not in self._sha:
            digest = hashlib.sha256()
            with (self.root / rel).open('rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    digest.update(block)
            self._sha[rel] = digest.hexdigest()
        return self._sha[rel]

    def size(self, rel):
        return (self.root / rel).stat().st_size


def target_path(url):
    """Where a downloaded file goes in the mirror."""
    match = RETIRED.match(url)
    if match:
        return unquote(match['path'])
    parts = urlsplit(url)
    return 'Other_Sources/' + parts.netloc.lower() + unquote(parts.path)


@lru_cache(maxsize=1)
def _links():
    return json.loads((ROOT / 'epfo/pdf_links.json').read_bytes())


def current_cdn(url):
    match = RETIRED.match(url)
    if not match:
        return None
    links = _links()
    moved = links['links'].get(unquote(match['path'])) or links['links'].get(match['path'])
    if moved and not moved.startswith('https://'):
        moved = links['new_prefix'] + moved
    return moved


def remote_size(session, url):
    try:
        response = session.head(url, allow_redirects=True, timeout=30)
        if response.status_code == 200 and response.headers.get('content-length'):
            return int(response.headers['content-length'])
    except requests.RequestException:
        pass
    return None


def locate(url, info, mirror, session, online):
    """(status, mirror path or None) for one used address."""
    sha = info['sha256']
    # A file this script added on an earlier run sits at its target path.
    added = target_path(url)
    if not RETIRED.match(url) and (mirror.root / added).is_file():
        if not sha or mirror.sha256(added) == sha:
            return 'present_added_earlier', added
    rel = mirror.by_source.get(url)
    if rel and (not sha or mirror.sha256(rel) == sha):
        return 'present_listed', rel
    match = RETIRED.match(url)
    if match:
        path = unquote(match['path'])
        hit = next((p for p in mirror.by_name.get(Path(path).name.lower(), []) if p.lower() == path.lower()), None)
        if hit and (not sha or mirror.sha256(hit) == sha):
            return 'present_same_path', hit
    name = Path(unquote(urlsplit(url).path)).name.lower()
    candidates = mirror.by_name.get(name, [])
    if sha:
        # Same name first; then any file in the statutes folder, whose names follow their own scheme.
        statutes = [r for names in mirror.by_title.values() for r in names]
        for candidate in [*candidates, *statutes]:
            if mirror.sha256(candidate) == sha:
                return 'present_same_hash', candidate
    elif candidates and online:
        size = remote_size(session, current_cdn(url) or url)
        for candidate in candidates:
            if size and mirror.size(candidate) == size:
                return 'present_same_size', candidate
    elif candidates:
        return 'unverified_same_name', candidates[0]
    if match and not sha:
        # Catalogue addresses with damaged spaces, or an extra year subfolder: same name in the same year folder.
        path = unquote(match['path'])
        year = '/'.join(path.split('/')[:2]).lower()
        for candidate in mirror.by_key.get(name_key(Path(path).name), []):
            if candidate.lower().startswith(year + '/'):
                return 'present_same_name_same_year', candidate
    if '/manuals/' in url.lower() and not sha:
        # The retired site's manuals were never archived; the statutes folder holds later uploads of the same titles.
        titles = mirror.by_title.get(title_key(Path(unquote(urlsplit(url).path)).name), [])
        if titles:
            return 'same_title_other_source', titles[0]
    return 'missing', None


@lru_cache(maxsize=1)
def local_originals():
    """{sha256: path} for PDFs already kept beside the curated histories or in the original-PDF cache."""
    from epfo.policy_pdfs import cache_dir

    found = {}
    for folder in (ROOT / 'policy_data', cache_dir()):
        for path in Path(folder).rglob('*.pdf') if Path(folder).exists() else []:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            found.setdefault(digest, path)
    return found


def copy_local(sha, destination):
    source = local_originals().get(sha) if sha else None
    if not source:
        return None
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(destination.name + '.part')
    part.write_bytes(source.read_bytes())
    part.replace(destination)
    return 'local_original'


def download(session, url, sha, destination, delay):
    """Fetch the first candidate source that gives a PDF (with the recorded hash, if any)."""
    sources = [(u, how) for u, how in ((current_cdn(url), 'cdn'), (url, 'url'), (ARCHIVE_RAW + url, 'archive')) if u]
    for source, how in sources:
        time.sleep(delay)
        try:
            response = session.get(source, timeout=120)
        except requests.RequestException:
            continue
        body = response.content
        if response.status_code != 200 or not body.startswith(b'%PDF-'):
            continue
        if sha and hashlib.sha256(body).hexdigest() != sha:
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        part = destination.with_name(destination.name + '.part')
        part.write_bytes(body)
        part.replace(destination)
        return how
    return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--root', type=Path, help='the mirror folder (default: OFFLINE_INDEX_ROOT in .env)')
    p.add_argument('--check', action='store_true', help='report only; download nothing')
    p.add_argument('--offline', action='store_true', help='no network: same-name files stay unverified')
    p.add_argument('--delay', type=float, default=1.0, help='seconds between requests')
    args = p.parse_args(argv)
    if not args.root:
        load_dotenv()
        if not os.environ.get('OFFLINE_INDEX_ROOT'):
            p.error('set OFFLINE_INDEX_ROOT in .env or pass --root')
        args.root = Path(os.environ['OFFLINE_INDEX_ROOT'])
    mirror = Mirror(args.root)
    used = used_pdfs()
    session = requests.Session()
    session.headers.update(HEADERS)
    rows, counts = [], defaultdict(int)
    for n, (url, info) in enumerate(sorted(used.items()), 1):
        status, rel = locate(url, info, mirror, session, online=not args.offline)
        if status == 'missing' and not args.check:
            destination = mirror.root / target_path(url)
            if destination.exists():
                status, rel = 'kept_existing_file_differs', None
            else:
                how = copy_local(info['sha256'], destination) or download(
                    session, url, info['sha256'], destination, args.delay
                )
                if how:
                    status, rel = f'added_from_{how}', destination.relative_to(mirror.root).as_posix()
                else:
                    status = 'unavailable'
        counts[status] += 1
        rows.append(
            dict(
                url=url,
                uses=' '.join(sorted(info['uses'])),
                status=status,
                mirror_path=rel or '',
                sha256=info['sha256'] or '',
            )
        )
        if n % 500 == 0:
            print(f'  {n}/{len(used)} checked', flush=True)
    if not args.check:
        with (mirror.root / REPORT).open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f'{len(used)} PDF addresses used: {dict(sorted(counts.items()))}')
    for row in rows:
        if row['status'] in ('missing', 'unavailable', 'kept_existing_file_differs', 'unverified_same_name'):
            print(f'  {row["status"]}: {row["url"]} ({row["uses"]})')
    return 0 if not counts.get('unavailable') else 1


if __name__ == '__main__':
    sys.exit(main())
