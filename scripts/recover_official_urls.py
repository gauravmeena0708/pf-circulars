"""Find which offline circulars are still online on the issuer's CDN, for every file and not only the listed ones.

The retired site kept circulars in year folders. The new site put them in one flat WordPress upload folder (2025/09) and
added "-1", "-2" ... to repeated names, so the folders cannot be matched one to one. Files are matched by fingerprint:
the CDN's ETag of a file uploaded in one part is normally its MD5, so a match points to the local original without
downloading it. That is a provisional match. Only ``confirm``, which downloads the file and checks its SHA-256, makes it
verified; a file that fails that check is never reported as a match, whatever its ETag says.

    python -m scripts.recover_official_urls inventory          # SHA-256 and MD5 of the offline circulars
    python -m scripts.recover_official_urls harvest            # PDF links on the site's public pages (sitemap, listing)
    python -m scripts.recover_official_urls probe [--names N]  # ask the CDN for the names WordPress would have given
    python -m scripts.recover_official_urls probe --host site  # the same on the site's own host, which has other files
    python -m scripts.recover_official_urls evidence --file F  # take over downloads checked elsewhere (JSON lines)
    python -m scripts.recover_official_urls compare            # same name, other bytes: compare the content
    python -m scripts.recover_official_urls confirm --size 60  # download fingerprint matches, check the SHA-256
    python -m scripts.recover_official_urls report --out <dir>
    python -m scripts.recover_official_urls links              # add the verified addresses to epfo/pdf_links.json

Everything is kept in one SQLite cache, so each step can be stopped and resumed. Requests share one rate limit. The
media inventory (REST API) needs a login and the upload folders refuse listing; neither is worked around.

A published address is kept exactly as published. The same path on another host is a separate candidate with its own
answer: the CDN refuses files that the site's own host serves. That host's ETag is no MD5, so there a file of the right
size is downloaded and its SHA-256 checked at once.

The site's own host answers 404 for a name it does not have. The CDN answers 403 both for a file it does not have and for one it will not serve. A name that was not found is
therefore recorded as "not served under this name", never as proof that the circular is not online.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
import tempfile
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote, unquote, urljoin, urlsplit

import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import fetch
from scripts import resolve_pdf_links as resolver
from scripts.resolve_pdf_links import CDN, MIGRATION_FOLDER, wordpress_name

CDN_HOST = urlsplit(CDN).netloc
SITE = 'https://www.epfo.gov.in/'
# A file that is known to be there: when it stops answering, the misses around it mean nothing.
SENTINEL = '2025/09/EPFAT.pdf'
SITE_FILES = 'https://pmvbry.epfindia.gov.in/wp-content/uploads/'
HOSTS = {'cdn': CDN, 'site': SITE_FILES}
SENTINEL_EVERY = 200
SCHEMA = """
create table if not exists files (path text primary key, size integer, mtime real, sha256 text, md5 text);
create table if not exists urls (url text primary key, status integer, etag text, size integer, modified text,
    source text, checked_at text);
create table if not exists pages (url text primary key, status integer, links integer, checked_at text);
create table if not exists page_links (page text, url text, primary key (page, url));
create table if not exists comparisons (sha256 text, url text, equivalent integer, looks_alike integer, reasons text,
    checked_at text, primary key (sha256, url));
create table if not exists confirmations (url text primary key, sha256 text, matches integer, checked_at text);
"""


def now():
    return datetime.now(UTC).isoformat(timespec='seconds')


class Stopped(RuntimeError):
    """The site stopped answering normally."""


class Client:
    """Requests at a fixed overall rate, backing off when the site asks for it."""

    def __init__(self, delay, session=None):
        self.delay, self.lock, self.next, self.count = delay, threading.Lock(), 0.0, 0
        self.session = session or requests.Session()
        self.session.headers.update({**fetch.HEADERS, 'Accept-Encoding': 'identity'})

    def ask(self, method, url, **options):
        for attempt in range(5):
            with self.lock:
                wait = self.next - time.monotonic()
                self.next = max(self.next, time.monotonic()) + self.delay
                self.count += 1
            time.sleep(max(0, wait))
            try:
                response = self.session.request(method, url, timeout=60, **options)
            except requests.RequestException:
                time.sleep(5 * (attempt + 1))
                continue
            if response.status_code == 429 or response.status_code >= 500:
                after = response.headers.get('retry-after') or ''
                with self.lock:  # everyone waits, not only this request
                    self.next = max(
                        self.next, time.monotonic() + (int(after) if after.isdigit() else 30 * (attempt + 1))
                    )
                continue
            return response
        raise Stopped(f'no usable answer for {url}')

    def head(self, url):
        """(status, etag, size, modified) of a file."""
        r = self.ask('HEAD', url, allow_redirects=False)
        etag = r.headers.get('ETag', '').removeprefix('W/').strip('"')
        size = r.headers.get('Content-Length', '')
        return r.status_code, etag or None, int(size) if size.isdigit() else None, r.headers.get('Last-Modified')


def connect(path):
    db = sqlite3.connect(path, check_same_thread=False)
    db.executescript(SCHEMA)
    return db


def save_url(db, url, answer, source):
    db.execute('insert or replace into urls values (?,?,?,?,?,?,?)', (url, *answer, source, now()))


def cdn_url(name, folder=MIGRATION_FOLDER):
    return CDN + folder + quote(name)


def wordpress_stem(filename):
    """The name, without extension, that WordPress gives an upload (sanitize_file_name).

    It drops brackets and signs, turns spaces into "-", and adds "_" to a middle part that looks like an extension:
    "NDC_1(3)2009_Gen.Corr._3613.pdf" becomes "NDC_132009_Gen.Corr_._3613.pdf".
    """
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"[?\[\]/\\=<>:;,'\"&$#*()|~`!{}%+\u2019\u00ab\u00bb\u201d\u201c]", '', stem)
    stem = re.sub(r'[\s-]+', '-', stem).lstrip('.-_')
    first, *middle = stem.split('.')
    if not middle:
        return first
    *middle, last = middle
    return '.'.join([first, *(m + '_' if re.fullmatch(r'[a-zA-Z]{2,5}\d?', m) else m for m in middle), last])


def stems(filename):
    """Names, without extension, under which an offline file may be online; the likeliest first."""
    name = unquote(filename).replace('\xa0', ' ')
    first = wordpress_stem(name)
    # The offline copy sometimes kept "%20" as "20", and trailing signs were sometimes dropped.
    forms = [
        first,
        os.path.splitext(wordpress_name(name))[0],
        re.sub(r'(?<=[a-z])-20(?=[a-z])', '-', first, flags=re.I),
    ]
    return [f for f in dict.fromkeys(forms) if f]


# (folder, suffix) in the order in which they found the most of the files already known to be online. A plain name can
# be missing while "-2" or "-5" is there, so a miss never ends the search.
WAVES = [
    [('2025/09/', '')],
    [('2025/09/', '-1')],
    [('2025/09/', '-2')],
    [('2025/09/', '-3')],
    [('2025/09/', f'-{n}') for n in (4, 5)],
    [('2025/09/', f'-{n}') for n in (6, 7)],
    [('2025/09/', s) for s in ('-10', '-1-1', '-8', '-9', '-11')],
]
LATER = [('2025/09/', f'-{n}') for n in range(12, 23)]  # only for names that are online with other bytes
# Uploads after the migration, by the year folder of the offline file.
RECENT = {
    'Y2026-2027': ('2026/12/', '2026/05/', '2026/11/'),
    'Y2025-2026': ('2026/12/', '2026/05/', '2025/12/', '2025/11/', '2025/10/', '2026/01/', '2026/02/'),
    'Y2024-2025': ('2025/07/', '2025/11/'),
    'Y2023-2024': ('2025/07/', '2025/11/'),
    'Y2020-2021': ('2025/11/',),
    'Y2019-2020': ('2025/11/',),
}


def attempts(path, wave, base=CDN):
    """Addresses to ask for one offline file in one wave."""
    year, name = path.split('/')[1], path.rsplit('/', 1)[-1]
    urls = [base + folder + quote(stem + suffix) + '.pdf' for folder, suffix in WAVES[wave] for stem in stems(name)[:2]]
    if wave == 0:  # later uploads kept the original name, with its spaces and signs
        raw = os.path.splitext(unquote(name))[0]
        names = dict.fromkeys([raw, wordpress_stem(name)])
        urls += [base + folder + quote(n) + '.pdf' for folder in RECENT.get(year, ()) for n in names]
    return urls


# Steps


def inventory(db, mirror, **_):
    known = {p: (s, m) for p, s, m in db.execute('select path, size, mtime from files')}
    jobs = []
    for path in (mirror / 'Circulars').rglob('*'):
        if path.suffix.lower() == '.pdf':
            stat = path.stat()
            rel = path.relative_to(mirror).as_posix()
            if known.get(rel) != (stat.st_size, stat.st_mtime):
                jobs.append((rel, path, stat))

    def work(job):
        rel, path, stat = job
        sha, md5 = hashlib.sha256(), hashlib.md5()
        with path.open('rb') as f:
            while block := f.read(1 << 20):
                sha.update(block)
                md5.update(block)
        return rel, stat.st_size, stat.st_mtime, sha.hexdigest(), md5.hexdigest()

    with ThreadPoolExecutor(4) as pool:
        for n, row in enumerate(pool.map(work, jobs), 1):
            db.execute('insert or replace into files values (?,?,?,?,?)', row)
            if n % 500 == 0:
                db.commit()
    db.commit()
    print(db.execute('select count(*), count(distinct sha256), count(distinct md5) from files').fetchone())


def pdf_links(html, base):
    """Addresses of PDFs on the issuer's own hosts in a page, on the host under which they are published."""
    found = set()
    for raw in re.findall(r'''(?:href|src|data-[\w-]+)\s*=\s*["']([^"']+?\.pdf)(?:[?#][^"']*)?["']''', html, re.I):
        url = urljoin(base, raw.replace('&amp;', '&').replace('&#038;', '&').strip())
        if official(url):
            head, path = url.split('/wp-content/uploads/', 1)
            found.add(head + '/wp-content/uploads/' + quote(unquote(path)))
    return found


def official(url):
    host = urlsplit(url).hostname or ''
    return '/wp-content/uploads/' in url and (host + '/').endswith(('.epfindia.gov.in/', '.epfo.gov.in/'))


def alternates(url):
    """The same upload path on the issuer's other file hosts."""
    path = url.split('/wp-content/uploads/', 1)[1]
    return [base + path for base in HOSTS.values() if base + path != url]


def harvest(db, client, listing_html=None, limit=None, **_):
    """PDF links on every page the public sitemap names. Circular pages repeat the listing, so they come last."""
    found = {}
    if listing_html:
        for url in pdf_links(Path(listing_html).read_text(encoding='utf8'), SITE):
            found[url] = 'listing'
    index = client.ask('GET', SITE + 'wp-sitemap.xml').text
    pages = []
    for sitemap in re.findall(r'<loc>(.*?)</loc>', index):
        if 'sitemap-users' not in sitemap:
            pages += re.findall(r'<loc>(.*?)</loc>', client.ask('GET', sitemap).text)
    done = {
        u
        for (u,) in db.execute(
            'select url from pages where status = 200 and (links = 0 or url in (select page from page_links))'
        )
    }
    pages = [p for p in dict.fromkeys(pages) if p not in done and '/circular/' not in p][:limit]
    print(f'{len(found)} listed files, {len(pages)} public pages to read')
    for page in pages:
        response = client.ask('GET', page)
        links = pdf_links(response.text, page) if response.status_code == 200 else set()
        db.execute('insert or replace into pages values (?,?,?,?)', (page, response.status_code, len(links), now()))
        db.executemany('insert or ignore into page_links values (?,?)', [(page, url) for url in links])
        db.commit()
    for (url,) in db.execute('select distinct url from page_links'):
        found.setdefault(url, 'public_page')
    if listing_html:  # an address that no page publishes any more, or never did, is only a candidate
        db.execute("update urls set source = 'alternate_host' where source in ('listing', 'public_page')")
    for url, source in found.items():
        db.execute(
            'insert into urls (url, status, source) values (?, null, ?) on conflict (url) do update set source = ?',
            (url, source, source),
        )
    for _, new in json.loads((ROOT / 'epfo/pdf_links.json').read_bytes())['links'].items():
        db.execute(
            'insert or ignore into urls (url, status, source) values (?, null, ?)',
            (new if new.startswith('https://') else CDN + new, 'pdf_links.json'),
        )
    db.commit()
    todo = [u for (u,) in db.execute('select url from urls where status is null')]
    print(f'{len(todo)} files to ask about')
    check_many(db, client, todo)
    refused = db.execute("select url from urls where source in ('listing', 'public_page') and status <> 200").fetchall()
    for url in [a for (u,) in refused for a in alternates(u)]:
        db.execute("insert or ignore into urls (url, status, source) values (?, null, 'alternate_host')", (url,))
    db.commit()
    check_many(db, client, [u for (u,) in db.execute('select url from urls where status is null')])


def check_many(db, client, urls):
    sources = dict(db.execute('select url, source from urls'))
    with ThreadPoolExecutor(4) as pool:
        for n, (url, answer) in enumerate(pool.map(lambda u: (u, client.head(u)), urls), 1):
            save_url(db, url, answer, sources.get(url))
            if n % 50 == 0:
                db.commit()
    db.commit()


def matching_urls(db):
    """[(url, etag)] of files that are served, without those whose downloaded bytes were not the offline original."""
    return db.execute(
        '''select url, etag from urls where status = 200 and etag is not null
        and url not in (select url from confirmations where matches = 0) order by length(url) desc, url desc'''
    ).fetchall()


def online_md5(db):
    """MD5 of the files found online: by the CDN's fingerprint, or downloaded from any host and checked."""
    verified = db.execute(
        'select md5 from files where sha256 in (select sha256 from confirmations where matches = 1)'
    ).fetchall()
    return {etag for _, etag in matching_urls(db)} | {md5 for (md5,) in verified}


def ask_all(db, client, urls, workers=4, deadline=None):
    """Ask about addresses that are not in the cache; the number asked. A batch counts only if the CDN is well."""
    urls = list(urls)
    known = {u for (u,) in db.execute('select url from urls where status is not null')}
    todo = [u for u in dict.fromkeys(urls) if u not in known]
    asked = 0
    with ThreadPoolExecutor(workers) as pool:
        for start in range(0, len(todo), SENTINEL_EVERY):
            if deadline and time.monotonic() > deadline:
                raise Stopped('time limit reached')
            batch = todo[start : start + SENTINEL_EVERY]
            answers = list(pool.map(client.head, batch))
            if client.head(urls[0].split('/uploads/')[0] + '/uploads/' + SENTINEL)[0] != 200:
                raise Stopped('the host stopped serving a known file; this batch was not recorded')
            for url, answer in zip(batch, answers):
                save_url(db, url, answer, 'name')
            db.commit()
            asked += len(batch)
    return asked


def probe(db, client, names=None, max_minutes=None, seed=7, numbers=400, waves=None, host='cdn', **_):
    """Ask for the offline files that were not found yet, wave by wave. ``names`` limits it to a random sample."""
    deadline = time.monotonic() + max_minutes * 60 if max_minutes else None
    base = HOSTS[host]
    ask_all(db, client, [f'{base}{MIGRATION_FOLDER}{n}.pdf' for n in range(1, numbers + 1)], deadline=deadline)
    files = defaultdict(list)
    for path, md5 in db.execute('select path, md5 from files order by path'):
        files[md5].append(path)
    order = sorted(files)
    random.Random(seed).shuffle(order)
    order = order[:names]
    before = len(online_md5(db) & set(order))
    print(f'{len(order)} distinct files, {before} already found', flush=True)
    for wave in range(min(waves or len(WAVES), len(WAVES))):
        online = online_md5(db)
        left = [m for m in order if m not in online]
        asked = ask_all(
            db, client, [u for m in left for p in files[m] for u in attempts(p, wave, base)], deadline=deadline
        )
        confirm_by_size(db, client)
        found = len(online_md5(db) & set(order)) - before
        print(f'wave {wave + 1}/{len(WAVES)}: {len(left)} files, {asked} requests, {found} new so far', flush=True)
    online = online_md5(db)
    served = {u.rsplit('/', 1)[-1] for (u,) in db.execute('select url from urls where status = 200')}
    served = {re.sub(r'(?:-\d{1,2})+$', '', unquote(u)[:-4]) for u in served}
    more = [
        base + folder + quote(stem + suffix) + '.pdf'
        for m in order
        if m not in online
        for p in files[m]
        for stem in stems(p.rsplit('/', 1)[-1])[:1]
        if stem in served
        for folder, suffix in LATER
    ]
    asked = ask_all(db, client, more, deadline=deadline)
    confirm_by_size(db, client)
    print(f'names online with other bytes: {asked} requests, {len(online_md5(db) & set(order)) - before} new in all')


def name_candidates(db):
    """{sha256: [url]} of files online under an offline name but with other bytes, for files not found exactly."""
    found = online_md5(db)
    online = {u: e for u, e in db.execute('select url, etag from urls where status = 200')}
    by_stem = defaultdict(list)
    known = {u for (u,) in db.execute('select url from confirmations where matches = 1')}
    for url in online:
        if url in known:  # it is another offline file
            continue
        by_stem[re.sub(r'(?:-\d{1,2})+$', '', os.path.splitext(unquote(url.rsplit('/', 1)[-1]))[0]).casefold()].append(
            url
        )
    out = defaultdict(set)
    for path, sha, md5 in db.execute('select path, sha256, md5 from files'):
        if md5 in found:
            continue
        for stem in stems(path.rsplit('/', 1)[-1]):
            out[sha].update(by_stem.get(re.sub(r'(?:-\d{1,2})+$', '', stem).casefold(), ()))
    return {sha: sorted(urls) for sha, urls in out.items() if urls}


def compare(db, client, mirror, limit=None, per_file=3, max_bytes=40_000_000, **_):
    """Download same-name files with other bytes and compare their content with the offline original."""
    from epfo import offline_index as oi
    from scripts.pdf_equivalence import compare_pdfs

    def ocr(path, page):
        return oi.ocr_page(path, page, 'eng+hin' if hindi else 'eng')[0]

    oi.configure_tesseract(Path(os.environ['TESSDATA_PREFIX']) if os.environ.get('TESSDATA_PREFIX') else None)
    done = set(db.execute('select sha256, url from comparisons'))
    paths = {sha: path for path, sha in db.execute('select path, sha256 from files order by path desc')}
    # An online file that is byte for byte another offline circular is that circular, not a new form of this one.
    others = {m for (m,) in db.execute('select md5 from files')}
    etags = dict(db.execute('select url, etag from urls'))
    jobs = [
        (sha, url)
        for sha, urls in sorted(name_candidates(db).items())
        for url in [u for u in urls if etags.get(u) not in others][:per_file]
        if (sha, url) not in done
    ][:limit]
    print(f'{len(jobs)} pairs to compare', flush=True)
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / 'online.pdf'
        for sha, url in jobs:
            response = client.ask('GET', url)
            if (
                response.status_code != 200
                or b'%PDF' not in response.content[:1024]
                or len(response.content) > max_bytes
            ):
                result = {
                    'equivalent': False,
                    'looks_alike': False,
                    'reasons': [f'not compared: {response.status_code}'],
                }
            else:
                copy.write_bytes(response.content)
                hindi = 'hindi' in paths[sha].lower()
                result = compare_pdfs(mirror / paths[sha], copy, ocr)
            db.execute(
                'insert or replace into comparisons values (?,?,?,?,?,?)',
                (
                    sha,
                    url,
                    result['equivalent'],
                    result['looks_alike'],
                    json.dumps(result['reasons'], ensure_ascii=False),
                    now(),
                ),
            )
            db.commit()
    print(db.execute('select equivalent, looks_alike, count(*) from comparisons group by 1, 2').fetchall())


def confirm_by_size(db, client):
    """Download files of the site's own host that have the size of an offline file, and check the SHA-256."""
    offline = defaultdict(set)
    for size, sha in db.execute('select size, sha256 from files'):
        offline[size].add(sha)
    rows = db.execute(
        '''select url, size from urls where status = 200 and instr(url, ?) = 0
        and url not in (select url from confirmations) order by url''',
        (CDN_HOST,),
    ).fetchall()
    for url, size in rows:
        if size not in offline:
            continue
        response = client.ask('GET', url, allow_redirects=False)
        if response.status_code == 200:
            got = hashlib.sha256(response.content).hexdigest()
            db.execute('insert or replace into confirmations values (?,?,?,?)', (url, got, got in offline[size], now()))
            db.commit()


def evidence(db, file=None, **_):
    """Take over downloads made elsewhere: JSON lines with url, status, final (address after redirects) and sha."""
    offline = {s for (s,) in db.execute('select sha256 from files')}
    counts = Counter()
    for line in Path(file).read_text(encoding='utf8').splitlines():
        row = json.loads(line)
        if row['status'] != 200 or row['final'] != row['url'] or not official(row['url']):
            counts['skipped'] += 1
            continue
        db.execute(
            """insert into urls (url, status, source, checked_at) values (?, 200, 'evidence', ?)
            on conflict (url) do update set status = 200""",
            (row['url'], now()),
        )
        match = row['sha'] in offline
        db.execute('insert or replace into confirmations values (?,?,?,?)', (row['url'], row['sha'], match, now()))
        counts['matches an offline file' if match else 'no offline file'] += 1
    db.commit()
    print(dict(counts))


def confirm(db, client, size=60, seed=7, **_):
    """Download fingerprint matches, one address for each offline file, and check the SHA-256."""
    sha = dict(db.execute('select md5, sha256 from files'))
    verified = {s for (s,) in db.execute('select sha256 from confirmations where matches = 1')}
    asked = {u for (u,) in db.execute('select url from confirmations')}
    matches = {sha[e]: u for u, e in matching_urls(db) if e in sha and sha[e] not in verified and u not in asked}
    matches = sorted(matches.items())
    confirm_by_size(db, client)
    failed = 0
    for expected, url in random.Random(seed).sample(matches, min(size, len(matches))):
        response = client.ask('GET', url)
        if response.status_code != 200:  # says nothing about the bytes, so nothing is recorded
            failed += 1
            continue
        got = hashlib.sha256(response.content).hexdigest()
        db.execute('insert or replace into confirmations values (?,?,?,?)', (url, got, got == expected, now()))
        db.commit()
    print(
        'confirmed by SHA-256 (matches, files):',
        db.execute('select sum(matches), count(*) from confirmations').fetchone(),
        f'not downloaded: {failed}',
    )


# Report

STATUSES = {
    'VERIFIED_EXACT_HASH': 'the online file was downloaded and its SHA-256 is that of the offline original',
    'FINGERPRINT_MATCH': 'provisional: the ETag equals the MD5 of the offline original; the file was not downloaded',
    'VERIFIED_CONTENT_EQUIVALENT': 'other bytes; dates, numbers, operative words, text and page pictures all agree',
    'HIGH_CONFIDENCE_CANDIDATE': 'unverified: looks the same, but the text could not prove it',
    'AMBIGUOUS': 'unverified: a file with this name is online and its content differs or was not compared',
    'UNRESOLVED': 'no candidate found under the names tried, if any; it may still be online under another name',
}


def verified_urls(db):
    """{sha256: [address]} of checked downloads; published addresses before those that were only guessed."""
    rows = db.execute(
        """select c.sha256, c.url from confirmations c left join urls u on u.url = c.url
        where c.matches = 1 order by coalesce(u.source, '') not in ('listing', 'public_page'), length(c.url), c.url"""
    )
    out = defaultdict(list)
    for sha, url in rows:
        out[sha].append(url)
    return out


def statuses(db):
    """{sha256: (status, url, note)} for every distinct offline file."""
    by_etag = {etag: url for url, etag in matching_urls(db)}
    downloaded = {sha: urls[0] for sha, urls in verified_urls(db).items()}
    failed = defaultdict(list)
    for etag, url in db.execute(
        'select u.etag, u.url from urls u join confirmations c on c.url = u.url where c.matches = 0'
    ):
        failed[etag].append(url)
    answers = dict(db.execute('select url, status from urls where status is not null'))
    tried = defaultdict(Counter)
    for path, sha in db.execute('select path, sha256 from files'):
        for host, base in HOSTS.items():
            for url in {u for wave in range(len(WAVES)) for u in attempts(path, wave, base)}:
                if url in answers:
                    tried[sha][host, answers[url]] += 1
    compared = defaultdict(list)
    for sha, url, equal, alike, reasons in db.execute(
        'select sha256, url, equivalent, looks_alike, reasons from comparisons'
    ):
        compared[sha].append((equal, alike, url, '; '.join(json.loads(reasons)[:3])))
    names = name_candidates(db)
    out = {}
    for sha, md5 in db.execute('select distinct sha256, md5 from files'):
        if sha in downloaded:
            out[sha] = ('VERIFIED_EXACT_HASH', downloaded[sha], '')
            continue
        if md5 in by_etag:
            out[sha] = ('FINGERPRINT_MATCH', by_etag[md5], '')
            continue
        best = max(compared.get(sha, []), default=None, key=lambda c: c[:2])
        if best and best[0]:
            out[sha] = ('VERIFIED_CONTENT_EQUIVALENT', best[2], '')
        elif best and best[1]:
            out[sha] = ('HIGH_CONFIDENCE_CANDIDATE', best[2], best[3])
        elif sha in names:
            out[sha] = ('AMBIGUOUS', best[2] if best else names[sha][0], best[3] if best else 'content not compared')
        else:
            seen = ', '.join(f'{n} answered {code} ({host})' for (host, code), n in sorted(tried[sha].items()))
            out[sha] = ('UNRESOLVED', '', f'names asked: {seen}' if seen else 'no name asked yet')
        if md5 in failed:
            state, url, note = out[sha]
            warning = f'SHA-256 of the download differs although the ETag matches: {failed[md5][0]}'
            out[sha] = ('AMBIGUOUS' if state == 'UNRESOLVED' else state, url or failed[md5][0], warning)
    return out


def report(db, out, **_):
    out.mkdir(parents=True, exist_ok=True)
    status = statuses(db)
    verified = verified_urls(db)
    sources = dict(db.execute('select url, source from urls'))
    new_links = write_lists(db, status, out)
    files = db.execute('select path, size, sha256 from files order by path').fetchall()
    folders, folder_unique = defaultdict(Counter), defaultdict(lambda: defaultdict(set))
    with (out / 'url_coverage.csv').open('w', encoding='utf8', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(
            ['offline_path', 'sha256', 'size', 'status', 'url', 'url_source', 'other_verified_urls', 'note']
        )
        for path, size, sha in files:
            state, url, note = status[sha]
            others = ' '.join(u for u in verified.get(sha, ()) if u != url)
            writer.writerow([path, sha, size, state, url, sources.get(url, ''), others, note])
            folder = path.split('/')[1] if path.count('/') > 1 else '(top)'
            folders[folder][state] += 1
            folder_unique[folder][state].add(sha)
    asked = db.execute('select count(*), sum(status = 200) from urls where status is not null').fetchone()
    summary = {
        'made_at': now(),
        'files': len(files),
        'unique_files': len(status),
        'status_meaning': STATUSES,
        'files_by_status': dict(Counter(status[sha][0] for *_, sha in files)),
        'unique_files_by_status': dict(Counter(s for s, *_ in status.values())),
        'folders': {
            k: {
                'files': sum(v.values()),
                **v,
                'unique_online': len(folder_unique[k]['VERIFIED_EXACT_HASH'] | folder_unique[k]['FINGERPRINT_MATCH']),
            }
            for k, v in sorted(folders.items())
        },
        'recorded_links_newly_verified': new_links,
        'names_asked_for': db.execute("select count(*) from urls where source = 'name'").fetchone()[0],
        'addresses_asked': asked[0],
        'addresses_serving_a_file': asked[1],
        'answer_meaning': {
            '200': 'served',
            '403': 'refused or missing: the CDN gives the same answer for both, so it is not proof of absence',
            '404': 'the site host has nothing at this address; the file may be at another one',
        },
        'address_answers': {
            host: dict(db.execute('select status, count(*) from urls where instr(url, ?) = 1 group by status', (base,)))
            for host, base in HOSTS.items()
        },
        'verified_by_host': dict(
            Counter(urlsplit(url).netloc for state, url, _ in status.values() if state == 'VERIFIED_EXACT_HASH')
        ),
        'listed_or_linked_addresses_not_served': [
            u
            for (u,) in db.execute(
                "select url from urls where source in ('listing', 'public_page') and status <> 200 order by url"
            )
        ],
        'cdn_files_not_in_the_offline_copy': sum(
            1
            for (e,) in db.execute(
                "select distinct etag from urls where status = 200 and etag not in (select md5 from files) "
                'and instr(url, ?) = 1',
                (CDN,),
            )
        ),
        'sha256_confirmations': db.execute('select sum(matches), count(*) from confirmations').fetchone(),
    }
    (out / 'url_coverage.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=1) + '\n', encoding='utf8', newline='\n'
    )
    print(
        json.dumps({k: v for k, v in summary.items() if k not in ('listed_or_linked_addresses_not_served',)}, indent=1)
    )


def write_lists(db, status, out, seed=7, each=25):
    """Verified addresses for recorded links that have no repair yet, and a sample of matches of every status."""
    repaired = json.loads((ROOT / 'epfo/pdf_links.json').read_bytes())['links']
    shas = dict(db.execute('select path, sha256 from files'))
    rows = [
        [resolver.OLD_PREFIX + key, url, shas['Circulars/' + unquote(key)]]
        for key, url in verified_links(db, status).items()
        if key not in repaired
    ]
    with (out / 'new_verified_links.csv').open('w', encoding='utf8', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([['recorded_url', 'verified_url', 'sha256'], *rows])
    groups = defaultdict(list)
    for path, sha in sorted(shas.items()):
        groups[status[sha][0]].append([path, sha, *status[sha]])
    sample = [
        row
        for state in STATUSES
        for row in sorted(random.Random(seed).sample(groups[state], min(each, len(groups[state]))))
    ]
    with (out / 'url_matches_sample.csv').open('w', encoding='utf8', newline='') as f:
        csv.writer(f, lineterminator='\n').writerows([['offline_path', 'sha256', 'status', 'url', 'note'], *sample])
    return len(rows)


def verified_links(db, status):
    """{recorded path on the retired site: address} for recorded circulars whose file was downloaded and checked."""
    records = json.loads((ROOT / 'circular-data.json').read_bytes())
    shas = dict(db.execute('select path, sha256 from files'))
    out = {}
    for key in resolver.old_links(records, resolver.policy_sources()):
        state, url, _ = status.get(shas.get('Circulars/' + unquote(key)), ('', '', ''))
        if state == 'VERIFIED_EXACT_HASH':
            out[key] = url
    return out


def links(db, **_):
    """Add verified addresses to the link map. Existing entries stay as they are."""
    known = json.loads(resolver.OUTPUT.read_bytes())['links']
    new = {k: u.removeprefix(CDN) for k, u in verified_links(db, statuses(db)).items() if k not in known}
    resolver.write_links(known | new)
    print(
        f'{len(known)} links kept, {len(new)} added, {sum(u.startswith("https://") for u in new.values())} not on the CDN'
    )


STEPS = {
    'links': links,
    'inventory': inventory,
    'harvest': harvest,
    'probe': probe,
    'evidence': evidence,
    'compare': compare,
    'confirm': confirm,
    'report': report,
}


def main(argv=None):
    from dotenv import load_dotenv

    load_dotenv(ROOT / '.env')
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('step', choices=STEPS)
    parser.add_argument('--cache', type=Path, default=ROOT / 'processed_pdf_data/corpus_audit/cdn_cache.sqlite')
    parser.add_argument('--mirror', default=os.environ.get('OFFLINE_INDEX_ROOT'), help='local copy of the old site')
    parser.add_argument('--delay', type=float, default=0.5, help='seconds between requests, over all workers')
    parser.add_argument('--listing-html', help='a saved copy of the circulars listing page')
    parser.add_argument('--names', type=int, help='probe: a random sample of this many files')
    parser.add_argument('--waves', type=int, help='probe: only the first rounds of name patterns')
    parser.add_argument('--max-minutes', type=float, help='probe: stop after this long')
    parser.add_argument('--host', choices=HOSTS, default='cdn', help='probe: where to ask')
    parser.add_argument('--file', help='evidence: JSON lines with url, status, final and sha')
    parser.add_argument('--limit', type=int, help='harvest: pages; compare: pairs')
    parser.add_argument('--size', type=int, default=60, help='confirm: files to download')
    parser.add_argument('--out', type=Path, default=ROOT / 'processed_pdf_data/corpus_audit')
    args = parser.parse_args(argv)
    if not args.mirror:
        sys.exit('Set OFFLINE_INDEX_ROOT or --mirror to the local copy of the website.')
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    options = vars(args) | {'mirror': Path(args.mirror.strip('\'"')), 'client': Client(args.delay)}
    db = connect(args.cache)
    try:
        STEPS[options.pop('step')](db, **options)
    except Stopped as error:
        db.commit()
        sys.exit(f'Stopped: {error}. Run the step again to continue.')
    finally:
        db.close()


if __name__ == '__main__':
    main()
