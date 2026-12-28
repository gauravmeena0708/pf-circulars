"""Find where the issuer's new site now serves circulars that were linked on the retired one.

The retired site served every circular at
https://www.epfindia.gov.in/site_docs/PDFs/Circulars/<year folder>/<file>.pdf and those
addresses now return 404. The new site moved part of that library to
https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/<yyyy>/<mm>/<file>.pdf, mostly under
2025/09, with names changed by WordPress (brackets, "&" and spaces dropped or turned into
"-", and "-1", "-2" added to repeated uploads).

For each old address this script tries, in order: the files the current listing links whose
name matches, then the WordPress form of the old name under 2025/09 and its "-1" to "-3"
variants. A candidate is accepted only when its size equals the local mirror copy of the old
file (OFFLINE_INDEX_ROOT/Circulars/<year folder>/<file>), because file names repeat across
year folders. Without a local copy, a single listing match is accepted.

Writes epfo/pdf_links.json, which the chatbot (epfo/official_links.py) and the Pages views (pdf-links.js, through
the archive build) use to point the old links at the
current file; old links left out of it are shown as an archived copy. Run it locally: the
issuer refuses GitHub-hosted runners.

    python scripts/resolve_pdf_links.py --cache <file outside the repo>
"""

import argparse
import json
import os
import re
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote, unquote

import requests
from dotenv import load_dotenv

from scripts import fetch

ROOT = Path(__file__).resolve().parents[1]
OLD_PREFIX = "https://www.epfindia.gov.in/site_docs/PDFs/Circulars/"
CDN = "https://pmvbry-cdn.epfindia.gov.in/wp-content/uploads/"
MIGRATION_FOLDER = "2025/09/"
OUTPUT = ROOT / "epfo/pdf_links.json"
_local = threading.local()
DELAY = 1.0  # seconds between one worker's requests; the CDN answers 429 to bursts


def wordpress_name(name):
    """The file name WordPress stores for an uploaded name (sanitize_file_name)."""
    stem, ext = os.path.splitext(name)
    stem = re.sub(r"[?\[\]/\\=<>:;,'\"&$#*()|~`!{}%+’«»”“]", "", stem)
    stem = re.sub(r"[\s-]+", "-", stem).strip(".-_")
    return stem + ext.lower()


def old_links(records, policy_sources=()):
    """Retired-site paths from the catalogue and from the curated histories' source records."""
    links = set()
    fields = ("english_pdf_link", "hindi_pdf_link", "source_url", "original_source_url")
    for record in (*records, *policy_sources):
        for field in fields:
            url = record.get(field) or ""
            if url.startswith(OLD_PREFIX):
                links.add(url[len(OLD_PREFIX) :])
    return sorted(links)


def policy_sources():
    for path in sorted((ROOT / "policy_data").glob("*/sources/*.json")):
        yield json.loads(path.read_bytes())


def remote_size(url):
    session = getattr(_local, "session", None)
    if session is None:
        session = _local.session = requests.Session()
        session.headers.update(fetch.HEADERS)
    for attempt in range(6):
        try:
            time.sleep(DELAY)
            response = session.head(url, timeout=40, allow_redirects=True)
        except requests.RequestException:
            time.sleep(5 * (attempt + 1))
            continue
        if response.status_code == 429 or response.status_code >= 500:
            # The CDN limits request rates; wait and ask again rather than record a miss.
            time.sleep(int(response.headers.get("retry-after") or 0) or 30 * (attempt + 1))
            continue
        if response.status_code == 200 and "pdf" in response.headers.get("content-type", ""):
            return int(response.headers.get("content-length") or -1)
        return None
    raise RuntimeError(f"no answer for {url}")


def resolve(path, listed, mirror):
    """Return (cdn path or None, how) for one old "<year folder>/<file>" path."""
    name = unquote(path.rsplit("/", 1)[-1])
    local = mirror / "Circulars" / unquote(path) if mirror else None
    local_size = local.stat().st_size if local and local.is_file() else None
    seen = set()
    candidates = [(url, "listing") for url in listed]
    candidates += [(CDN + MIGRATION_FOLDER + quote(wordpress_name(name)), "migrated")]
    stem, ext = os.path.splitext(wordpress_name(name))
    candidates += [(CDN + MIGRATION_FOLDER + quote(f"{stem}-{n}{ext}"), "migrated") for n in (1, 2, 3)]
    for url, how in candidates:
        if url in seen:
            continue
        seen.add(url)
        if local_size is None:
            if how == "listing" and len(listed) == 1:
                return url[len(CDN) :], "listing, no local copy to compare"
            continue
        size = remote_size(url)
        if size is None and how == "migrated":
            # WordPress adds "-n" only when the plain name is taken, so a missing name ends the series.
            break
        if size == local_size:
            return url[len(CDN) :], how
    return None, "not found"


def keep_known(found, paths):
    """Add recorded links this run did not find: recover_official_urls.py verified some under other names or hosts."""
    known = json.loads(OUTPUT.read_bytes())["links"] if OUTPUT.exists() else {}
    return {p: known[p] for p in paths if p in known} | found


def write_links(links):
    data = {"old_prefix": OLD_PREFIX, "new_prefix": CDN, "links": dict(sorted(links.items()))}
    OUTPUT.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf8", newline="\n")


def main(argv=None):
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--listing-html", help="a saved copy of the circulars listing page")
    parser.add_argument("--cache", help="JSON lines of earlier results, so a rerun skips them")
    parser.add_argument("--mirror", default=os.environ.get("OFFLINE_INDEX_ROOT"), help="local copy of the old site")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--delay", type=float, default=1.0, help="seconds between requests per worker")
    args = parser.parse_args(argv)
    global DELAY
    DELAY = args.delay
    mirror = Path(args.mirror.strip("'\"")) if args.mirror else None
    if not mirror or not (mirror / "Circulars").is_dir():
        sys.exit("A local copy of the old site's Circulars folder is needed (OFFLINE_INDEX_ROOT or --mirror).")

    html = Path(args.listing_html).read_text(encoding="utf8") if args.listing_html else fetch.download_listing()[0]
    by_key = defaultdict(set)
    for entry in fetch.parse_listing(html):
        if entry["url"].startswith(CDN) and fetch._file_key(entry["url"]):
            by_key[fetch._file_key(entry["url"])].add(entry["url"])

    records = json.loads((ROOT / "circular-data.json").read_bytes())
    paths = old_links(records, policy_sources())
    done = {}
    cache = Path(args.cache) if args.cache else None
    if cache and cache.exists():
        for line in cache.read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            done[row["old"]] = row
    todo = [p for p in paths if p not in done]
    print(f"{len(paths)} old links, {len(done)} from the cache, {len(todo)} to check")

    lock = threading.Lock()
    handle = cache.open("a", encoding="utf8") if cache else None

    def work(path):
        listed = sorted(by_key.get(fetch._file_key(OLD_PREFIX + path), set()))
        try:
            new, how = resolve(path, listed, mirror)
        except RuntimeError as error:
            # Not recorded, so the next run checks it again.
            print(f"  skipped {path}: {error}")
            return
        row = {"old": path, "new": new, "how": how}
        with lock:
            done[path] = row
            if handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            if len(done) % 500 == 0:
                print(f"  {len(done)} checked")

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(work, todo))
    if handle:
        handle.close()

    missing = [p for p in paths if p not in done]
    if missing:
        print(f"{len(missing)} links could not be checked; run again to finish them")
    links = keep_known({p: done[p]["new"] for p in paths if done.get(p, {}).get("new")}, paths)
    write_links(links)
    counts = defaultdict(int)
    for p in paths:
        counts[done[p]["how"] if p in done else "unchecked"] += 1
    print(f"Wrote {len(links)} of {len(paths)} links to {OUTPUT.relative_to(ROOT)}: {dict(counts)}")


if __name__ == "__main__":
    main()
