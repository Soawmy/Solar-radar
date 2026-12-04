from __future__ import annotations

import json
from pathlib import Path
from datetime import datetime
from email.utils import parsedate_to_datetime

import requests

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"
ROOT.mkdir(parents=True, exist_ok=True)

API = "https://data.minorplanetcenter.net/api/mpecs"

payload = {
    "terms": ["2004 MN4", "99942"],
    "issued_after": "2004-01-01 00:00:00",
    "issued_before": "2004-12-28 00:00:00",
}

print("Searching MPC MPEC API...")
response = requests.get(
    API,
    json=payload,
    timeout=60,
    headers={"Accept": "application/json"},
)
response.raise_for_status()

data = response.json()
results = data.get("results", {})

if not isinstance(results, dict):
    raise RuntimeError("Unexpected MPC API response structure")

unique = {}

for term, entries in results.items():
    if not isinstance(entries, list):
        continue

    for item in entries:
        fullname = item.get("fullname")
        link = item.get("link")
        pubdate = item.get("pubdate")

        if not fullname or not link or not pubdate:
            continue

        unique[fullname] = {
            "fullname": fullname,
            "title": item.get("title"),
            "pubdate": pubdate,
            "link": link,
            "matched_terms": sorted(set(
                unique.get(fullname, {}).get("matched_terms", []) + [term]
            )),
        }

records = list(unique.values())

for item in records:
    item["_sort"] = parsedate_to_datetime(item["pubdate"])

records.sort(key=lambda x: x["_sort"])

for item in records:
    item.pop("_sort")

output = {
    "object": "99942 Apophis (2004 MN4)",
    "query": payload,
    "source": API,
    "total_unique_mpecs": len(records),
    "mpecs": records,
}

path = ROOT / "apophis_mpec_timeline_v5.json"
path.write_text(json.dumps(output, indent=2))

print("\n========== 2. PUBLICATION TIMELINE ==========")
print(f"Unique MPECs found: {len(records)}\n")

existing = {
    p.stem.replace("K", "2004-", 1): p.name
    for p in ROOT.glob("K04*.txt")
}

for item in records:
    print(
        f"{item['pubdate']:<32} "
        f"{item['fullname']:<14} "
        f"{item['title']}"
    )

print("\n========== 3. CHECK PREVIOUSLY DOWNLOADED FILES ==========")

found = 0
for item in records:
    name = item["fullname"]
    parts = name.split("-")

    if len(parts) != 2:
        continue

    expected = f"K{parts[0][-2:]}{parts[1]}.txt"
    if (ROOT / expected).exists():
        print(f"AVAILABLE: {name} -> {expected}")
        found += 1
    else:
        print(f"MISSING:   {name} -> {expected}")

print(f"\nAlready downloaded: {found}/{len(records)}")

print("\n========== 4. VERIFY ==========")
assert records, "No MPEC records returned"
assert all(item.get("pubdate") and item.get("link") for item in records)

print("Timeline JSON:", path)
print("MPEC timeline retrieval successful.")
