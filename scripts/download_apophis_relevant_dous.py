from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from html.parser import HTMLParser

import requests

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"
ROOT.mkdir(parents=True, exist_ok=True)

SOURCE = "https://sbnmpc.astro.umd.edu/mpecwatch/byObject/object_K04M04N.html"

DOCUMENTS = {
    "2004-Y48": "https://www.minorplanetcenter.net/mpec/K04/K04Y48.html",
    "2004-Y51": "https://www.minorplanetcenter.net/mpec/K04/K04Y51.html",
    "2004-Y59": "https://www.minorplanetcenter.net/mpec/K04/K04Y59.html",
    "2004-Y65": "https://www.minorplanetcenter.net/mpec/K04/K04Y65.html",
}

class TextExtractor(HTMLParser):
    BLOCKS = {
        "br", "p", "div", "pre", "tr", "li",
        "h1", "h2", "h3", "table", "hr"
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "svg"}:
            self.skip += 1
        elif tag in self.BLOCKS and not self.skip:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "svg"} and self.skip:
            self.skip -= 1
        elif tag in self.BLOCKS and not self.skip:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(data)

    def get_text(self):
        lines = [
            line.rstrip()
            for line in "".join(self.parts).replace("\r", "").splitlines()
        ]
        return "\n".join(lines).strip() + "\n"

session = requests.Session()
session.headers["User-Agent"] = "SolarRadar historical research/1.0"

manifest = []

for fullname, url in DOCUMENTS.items():
    year, code = fullname.split("-")
    stem = f"K{year[-2:]}{code}"

    print(f"\n========== {fullname} ==========")
    response = session.get(url, timeout=60)
    response.raise_for_status()

    extractor = TextExtractor()
    extractor.feed(response.text)
    extracted = extractor.get_text()

    normalized = re.sub(r"\s+", " ", extracted).upper()

    if fullname.upper() not in normalized:
        raise RuntimeError(f"Wrong document returned for {fullname}")

    if "DAILY ORBIT UPDATE" not in normalized:
        raise RuntimeError(f"{fullname} is not a Daily Orbit Update")

    html_path = ROOT / f"{stem}.html"
    text_path = ROOT / f"{stem}.txt"

    html_path.write_bytes(response.content)
    text_path.write_text(extracted, encoding="utf-8")

    keywords = ("2004 MN4", "K04M04N", "99942")
    matching = [
        (i + 1, line.strip())
        for i, line in enumerate(extracted.splitlines())
        if any(word in line.upper() for word in keywords)
    ]

    record = {
        "mpec": fullname,
        "url": url,
        "source_object_history": SOURCE,
        "html_file": html_path.name,
        "text_file": text_path.name,
        "html_sha256": hashlib.sha256(response.content).hexdigest(),
        "bytes": len(response.content),
        "matching_lines": len(matching),
    }
    manifest.append(record)

    print("Saved:", text_path)
    print("Matching Apophis lines:", len(matching))

    for line_no, line in matching[:12]:
        print(f"  {line_no}: {line[:220]}")

    if not matching:
        print("No literal designation found; inspect full document.")

output = ROOT / "apophis_relevant_dous_v5.json"
output.write_text(json.dumps(manifest, indent=2))

print("\n========== FINAL VERIFICATION ==========")
for fullname in DOCUMENTS:
    year, code = fullname.split("-")
    path = ROOT / f"K{year[-2:]}{code}.txt"
    assert path.is_file() and path.stat().st_size > 0
    print("VERIFIED:", path.name)

assert len(manifest) == 4
print("Four Apophis-related Daily Orbit Updates downloaded.")
print("Manifest:", output)
