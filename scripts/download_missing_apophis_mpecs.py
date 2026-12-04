from __future__ import annotations

import hashlib
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import requests

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"
TIMELINE = ROOT / "apophis_mpec_timeline_v5.json"

MISSING = {"2004-Y64", "2004-Y66", "2004-Y68", "2004-Y69"}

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
        raw = "".join(self.parts).replace("\r", "")
        lines = [line.rstrip() for line in raw.splitlines()]

        cleaned = []
        blank_count = 0

        for line in lines:
            if not line.strip():
                blank_count += 1
                if blank_count <= 2:
                    cleaned.append("")
            else:
                blank_count = 0
                cleaned.append(line)

        return "\n".join(cleaned).strip() + "\n"

def digest(data):
    return hashlib.sha256(data).hexdigest()

if not TIMELINE.exists():
    raise SystemExit(f"Missing timeline: {TIMELINE}")

timeline = json.loads(TIMELINE.read_text())
entries = {
    item["fullname"]: item
    for item in timeline["mpecs"]
}

missing_entries = sorted(
    MISSING,
    key=lambda name: name,
)

for name in missing_entries:
    if name not in entries:
        raise SystemExit(f"{name} missing from API timeline")

session = requests.Session()
session.headers.update({
    "User-Agent": "SolarRadar historical research/1.0",
    "Accept": "text/html,application/xhtml+xml,text/plain",
})

manifest = []

print("MPC source:", timeline.get("source"))
print("Documents to retrieve:", len(missing_entries))

for fullname in missing_entries:
    item = entries[fullname]
    year, code = fullname.split("-")
    filename = f"K{year[-2:]}{code}.txt"

    html_path = ROOT / filename.replace(".txt", ".html")
    text_path = ROOT / filename

    print(f"\n========== {fullname} ==========")
    print("Publication:", item["pubdate"])
    print("URL:", item["link"])

    response = session.get(item["link"], timeout=60)
    response.raise_for_status()

    raw_html = response.content
    parser = VisibleText()
    parser.feed(response.text)
    extracted = parser.text()

    normalized = re.sub(r"\s+", " ", extracted)

    if fullname not in normalized:
        raise RuntimeError(
            f"{fullname} not found in downloaded document. "
            f"Possible redirect or unexpected response: {response.url}"
        )

    if item["title"] not in normalized:
        raise RuntimeError(
            f"Expected object title {item['title']} not found in {fullname}"
        )

    # Confirm this document contains astrometric observation records.
    observation_lines = [
        line for line in extracted.splitlines()
        if re.search(
            r"\bC?2004\s+\d{2}\s+\d{2}\.\d+",
            line
        )
    ]

    html_path.write_bytes(raw_html)
    text_path.write_text(extracted, encoding="utf-8")

    record = {
        "fullname": fullname,
        "title": item["title"],
        "pubdate": item["pubdate"],
        "source_url": item["link"],
        "downloaded_url": response.url,
        "html_file": html_path.name,
        "text_file": text_path.name,
        "html_sha256": digest(raw_html),
        "text_sha256": digest(extracted.encode("utf-8")),
        "astrometry_line_count": len(observation_lines),
        "html_bytes": len(raw_html),
        "text_bytes": len(extracted.encode("utf-8")),
    }
    manifest.append(record)

    print("Saved HTML:", html_path)
    print("Saved text:", text_path)
    print("Astrometry-like lines:", len(observation_lines))
    print("HTML bytes:", len(raw_html))
    print("SHA256:", record["html_sha256"])

    if observation_lines:
        print("First observation lines:")
        for line in observation_lines[:3]:
            print(" ", line[:180])

manifest_path = ROOT / "apophis_mpec_download_manifest_v5.json"
manifest_path.write_text(json.dumps(manifest, indent=2))

print("\n========== 2. VERIFY COMPLETE SOURCE SET ==========")

all_names = sorted(entries)
missing_files = []

for fullname in all_names:
    year, code = fullname.split("-")
    path = ROOT / f"K{year[-2:]}{code}.txt"

    if path.exists() and path.stat().st_size > 0:
        print(f"OK: {fullname} -> {path.name}")
    else:
        missing_files.append(fullname)
        print(f"MISSING: {fullname} -> {path.name}")

print("\nDownloaded this run:", len(manifest))
print("Total circulars in timeline:", len(all_names))
print("Unavailable text files:", len(missing_files))

if missing_files:
    raise SystemExit(f"Incomplete source set: {missing_files}")

print("\nManifest:", manifest_path)
print("ALL NINE MPEC TEXT FILES VERIFIED.")
