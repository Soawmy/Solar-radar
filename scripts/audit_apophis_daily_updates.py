from __future__ import annotations

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import requests

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"
API = "https://data.minorplanetcenter.net/api/mpecs"

TARGETS = [
    "2004-Y06", "2004-Y20", "2004-Y26", "2004-Y30",
    "2004-Y46", "2004-Y48", "2004-Y51", "2004-Y59",
    "2004-Y65", "2004-Y67",
]

class VisibleText(HTMLParser):
    BLOCKS = {
        "br", "hr", "p", "div", "pre", "tr",
        "h1", "h2", "h3", "li", "table"
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "svg"}:
            self.skip_depth += 1
        elif tag in self.BLOCKS and not self.skip_depth:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "svg"} and self.skip_depth:
            self.skip_depth -= 1
        elif tag in self.BLOCKS and not self.skip_depth:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.skip_depth:
            self.parts.append(data)

    def text(self):
        lines = [
            line.rstrip()
            for line in "".join(self.parts).replace("\r", "").splitlines()
        ]
        return "\n".join(lines).strip() + "\n"

print("========== 1. QUERY MPC FOR DAILY UPDATES ==========")

response = requests.get(
    API,
    json={
        "terms": TARGETS,
        "issued_after": "2004-12-17 00:00:00",
        "issued_before": "2004-12-28 00:00:00",
    },
    timeout=60,
    headers={"Accept": "application/json"},
)
response.raise_for_status()

data = response.json()
results = data.get("results", {})
found = {}

for entries in results.values():
    if not isinstance(entries, list):
        continue
    for item in entries:
        if item.get("fullname") in TARGETS:
            found[item["fullname"]] = item

missing = [target for target in TARGETS if target not in found]

print("Requested:", len(TARGETS))
print("Found:", len(found))
print("Not returned:", missing)

if missing:
    raise RuntimeError(
        "MPC API did not return every requested DOU. "
        "Stopping rather than guessing URLs."
    )

print("\n========== 2. DOWNLOAD AND INSPECT ==========")

session = requests.Session()
session.headers["User-Agent"] = "SolarRadar historical research/1.0"

manifest = []

for fullname in TARGETS:
    item = found[fullname]
    year, code = fullname.split("-")
    stem = f"K{year[-2:]}{code}"

    print(f"\n--- {fullname} ---")
    print("Published:", item["pubdate"])
    print("Source:", item["link"])

    r = session.get(item["link"], timeout=60)
    r.raise_for_status()

    parser = VisibleText()
    parser.feed(r.text)
    extracted = parser.text()

    if fullname not in re.sub(r"\s+", " ", extracted):
        raise RuntimeError(f"Unexpected document returned for {fullname}")

    html_path = ROOT / f"{stem}.html"
    text_path = ROOT / f"{stem}.txt"

    html_path.write_bytes(r.content)
    text_path.write_text(extracted, encoding="utf-8")

    lines = extracted.splitlines()

    designation_lines = [
        (i + 1, line.strip())
        for i, line in enumerate(lines)
        if re.search(r"2004\s+MN\s*4|K04M04N|99942", line, re.I)
    ]

    astrometry_lines = [
        (i + 1, line.strip())
        for i, line in enumerate(lines)
        if re.search(
            r"\b(?:t)?C?2004\s+\d{2}\s+\d{2}\.\d+",
            line
        )
    ]

    record = {
        "fullname": fullname,
        "pubdate": item["pubdate"],
        "url": item["link"],
        "html_file": html_path.name,
        "text_file": text_path.name,
        "designation_line_count": len(designation_lines),
        "astrometry_line_count": len(astrometry_lines),
        "html_sha256": hashlib.sha256(r.content).hexdigest(),
    }
    manifest.append(record)

    print("Apophis-related lines:", len(designation_lines))
    print("Astrometry-like lines:", len(astrometry_lines))

    for line_no, line in designation_lines[:12]:
        print(f"  {line_no}: {line[:220]}")

    if len(designation_lines) > 12:
        print(f"  ... {len(designation_lines) - 12} more")

    if not designation_lines:
        print("No explicit Apophis designation found.")

print("\n========== 3. SAVE AUDIT ==========")

output = ROOT / "apophis_daily_updates_audit_v5.json"
output.write_text(json.dumps(manifest, indent=2))

print("Documents inspected:", len(manifest))
print("Documents mentioning Apophis:",
      sum(x["designation_line_count"] > 0 for x in manifest))
print("Documents with astrometry-like lines:",
      sum(x["astrometry_line_count"] > 0 for x in manifest))
print("Manifest:", output)

assert len(manifest) == len(TARGETS)
print("DAILY UPDATE AUDIT COMPLETE.")
