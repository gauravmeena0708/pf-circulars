"""Extract paragraph anchors from a saved EPFO EPS 1995 HTML edition."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from bs4 import BeautifulSoup


def extract(raw):
    soup = BeautifulSoup(raw, "html.parser", from_encoding="utf-8")
    url = soup.select_one('link[rel="canonical"]')["href"]
    if url != "https://www.epfo.gov.in/eps-scheme/":
        raise ValueError("Unexpected source edition")
    anchors = {}
    for link in soup.select("a.toc-link"):
        label = link.get_text(strip=True)
        match = re.match(r"^(\d+)\.\s+", label)
        if not match:
            continue
        number = match[1]
        marker = soup.find(id=link["data-target"])
        body = marker.find_next_sibling()
        if body.name != "li" or marker.parent.name != "ol":
            # An omission notice can sit between lists. Never borrow the next paragraph.
            if body.name != "p" or not body.get_text(strip=True).startswith(f"[{number}."):
                raise ValueError(f"Unexpected paragraph markup for {label}")
        words = re.findall(r"\w+", body.get_text(" ", strip=True))
        if len(words) < 8 or number in anchors:
            raise ValueError(f"Check entry {label}")
        anchors[number] = {"heading": label, "fragment": marker["id"], "opening": " ".join(words[:10])}
    if not anchors:
        raise ValueError("Missing paragraph list")
    return {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "anchors": anchors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    args = parser.parse_args()
    output = Path("policy_data/eps_1995_anchors.json")
    output.write_text(json.dumps(extract(args.html.read_bytes()), ensure_ascii=False, indent=2) + "\n", "utf8")
