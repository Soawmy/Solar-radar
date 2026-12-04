from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"

DOCUMENTS = [
    "Y25", "Y48", "Y51", "Y59",
    "Y60", "Y63", "Y64", "Y65",
    "Y66", "Y68", "Y69", "Y70", "Y71",
]

MONTHS = {
    "JAN": 1, "FEB": 2, "MAR": 3, "APR": 4,
    "MAY": 5, "JUN": 6, "JUL": 7, "AUG": 8,
    "SEP": 9, "OCT": 10, "NOV": 11, "DEC": 12,
}

def issue_metadata(text, code):
    issued = re.search(
        r"Issued\s+(20\d{2})\s+([A-Za-z]{3})\.?\s+"
        r"(\d{1,2}),?\s*(\d{2}:\d{2})\s+UT",
        text,
        re.I,
    )

    if issued:
        year, month, day, clock = issued.groups()
        dt = datetime(
            int(year), MONTHS[month.upper()], int(day),
            int(clock[:2]), int(clock[3:]),
            tzinfo=timezone.utc,
        )
        return dt.isoformat(), "minute"

    daily = re.search(
        r"DAILY ORBIT UPDATE\s*\(\s*(20\d{2})\s+"
        r"([A-Za-z]{3})\.?\s+(\d{1,2})\s+UT\s*\)",
        text,
        re.I,
    )

    if daily:
        year, month, day = daily.groups()
        dt = datetime(
            int(year), MONTHS[month.upper()], int(day),
            tzinfo=timezone.utc,
        )
        return dt.date().isoformat(), "date-only"

    return None, "unknown"

def parse_mpc_observation(line):
    position = line.find("K04M04N")

    if position < 0:
        return None

    tail = line[position + len("K04M04N"):]

    # MPC1992 fields relative to the end of the designation:
    # discovery flag, Note 1, Note 2, date, RA, declination.
    if len(tail) < 44:
        return None

    date_field = tail[3:20].strip()
    ra_field = tail[20:32].strip()
    dec_field = tail[32:44].strip()

    date_match = re.fullmatch(
        r"(\d{4})\s+(\d{2})\s+(\d{2}\.\d+)",
        date_field,
    )

    if not date_match:
        return None

    if not re.fullmatch(
        r"\d{1,2}\s+\d{1,2}\s+\d{1,2}(?:\.\d+)?",
        ra_field,
    ):
        return None

    if not re.fullmatch(
        r"[+-]\d{1,2}\s+\d{1,2}\s+\d{1,2}(?:\.\d+)?",
        dec_field,
    ):
        return None

    year, month, fractional_day = date_match.groups()

    obs_time = (
        datetime(
            int(year), int(month), 1,
            tzinfo=timezone.utc,
        )
        + timedelta(days=float(fractional_day) - 1)
    )

    discovery_flag = tail[0]
    note1 = tail[1]
    note2 = tail[2]

    # The observatory code is the final three characters
    # in the standard 80-column optical observation record.
    observatory = tail[65:68].strip() if len(tail) >= 68 else ""

    magnitude_band = tail[53:59].strip() if len(tail) >= 59 else ""

    fingerprint_text = "|".join([
        obs_time.isoformat(),
        ra_field,
        dec_field,
        observatory,
    ])

    fingerprint = hashlib.sha256(
        fingerprint_text.encode()
    ).hexdigest()

    return {
        "observation_time_utc": obs_time.isoformat(),
        "ra_mpc": ra_field,
        "dec_mpc": dec_field,
        "discovery_flag": discovery_flag,
        "note1": note1,
        "note2": note2,
        "magnitude_band": magnitude_band,
        "observatory_code": observatory,
        "fingerprint": fingerprint,
        "raw_record": line.rstrip(),
    }

print("========== 1. VERIFY SOURCE FILES ==========")

missing = []

for code in DOCUMENTS:
    path = ROOT / f"K04{code}.txt"
    if not path.is_file() or path.stat().st_size == 0:
        missing.append(path.name)
    else:
        print(f"OK: {path.name} ({path.stat().st_size} bytes)")

if missing:
    raise SystemExit(f"Missing source documents: {missing}")

print("\n========== 2. PARSE OBSERVATIONS ==========")

all_observations = []
inventory = []
orbit_lines = []
rejected_lines = []

for code in DOCUMENTS:
    filename = f"K04{code}.txt"
    path = ROOT / filename
    text = path.read_text(errors="replace")
    issue_date, precision = issue_metadata(text, code)

    document_observations = []
    candidates = []
    rejected = []

    for line_number, line in enumerate(text.splitlines(), start=1):
        if "K04M04N" not in line:
            continue

        observation = parse_mpc_observation(line)

        if observation is not None:
            observation["document"] = filename
            observation["line_number"] = line_number
            document_observations.append(observation)
            all_observations.append(observation)
        else:
            stripped = line.strip()
            if stripped:
                candidates.append({
                    "document": filename,
                    "line_number": line_number,
                    "raw_record": stripped,
                })
                orbit_lines.append(candidates[-1])

    inventory.append({
        "document": filename,
        "issue_date_utc": issue_date,
        "issue_date_precision": precision,
        "observation_count": len(document_observations),
        "other_target_lines": len(candidates),
    })

    print(
        f"{filename}: "
        f"{len(document_observations)} astrometric records, "
        f"{len(candidates)} other target lines, "
        f"issue date={issue_date or 'unknown'} "
        f"({precision})"
    )

    if document_observations:
        for record in document_observations[:2]:
            print(
                "  ",
                record["observation_time_utc"],
                record["ra_mpc"],
                record["dec_mpc"],
                "discovery_flag=" + repr(record["discovery_flag"]),
                "obs=" + record["observatory_code"],
            )

print("\n========== 3. CHECK REPEATED OBSERVATIONS ==========")

appearances = defaultdict(list)

for record in all_observations:
    appearances[record["fingerprint"]].append(record["document"])

duplicates = {
    fingerprint: sorted(set(docs))
    for fingerprint, docs in appearances.items()
    if len(set(docs)) > 1
}

print("Total observation appearances:", len(all_observations))
print("Unique exact observation fingerprints:", len(appearances))
print("Observations repeated across documents:", len(duplicates))

for fingerprint, docs in list(duplicates.items())[:15]:
    print(f"  {fingerprint[:12]}: {', '.join(docs)}")

print("\n========== 4. DISCOVERY AND PRE-DISCOVERY CHECK ==========")

discovery = [
    record for record in all_observations
    if record["discovery_flag"] == "*"
]

march = [
    record for record in all_observations
    if record["observation_time_utc"].startswith("2004-03-15")
]

june = [
    record for record in all_observations
    if record["observation_time_utc"].startswith("2004-06-19")
]

print("Records carrying discovery asterisk:", len(discovery))
print("Records measured March 15, 2004:", len(march))
print("Records measured June 19, 2004:", len(june))

print("\nMarch records:")
for record in march[:8]:
    print(
        record["document"],
        record["observation_time_utc"],
        record["ra_mpc"],
        record["dec_mpc"],
    )

print("\nJune discovery records:")
for record in june[:8]:
    print(
        record["document"],
        record["observation_time_utc"],
        record["ra_mpc"],
        record["dec_mpc"],
        "flag=" + repr(record["discovery_flag"]),
    )

print("\n========== 5. SAVE REPORTS ==========")

json_path = ROOT / "apophis_all_mpec_observations_v5.json"
csv_path = ROOT / "apophis_all_mpec_observations_v5.csv"
inventory_path = ROOT / "apophis_all_mpec_inventory_v5.csv"
orbit_path = ROOT / "apophis_mpec_orbit_candidate_lines_v5.json"

json_path.write_text(json.dumps({
    "object": "99942 Apophis / 2004 MN4",
    "source_documents": inventory,
    "total_observation_appearances": len(all_observations),
    "unique_exact_observations": len(appearances),
    "duplicate_fingerprints": duplicates,
    "observations": all_observations,
}, indent=2))

if all_observations:
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(all_observations[0].keys()),
        )
        writer.writeheader()
        writer.writerows(all_observations)

with inventory_path.open("w", newline="") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=list(inventory[0].keys()),
    )
    writer.writeheader()
    writer.writerows(inventory)

orbit_path.write_text(json.dumps(orbit_lines, indent=2))

print("JSON:", json_path)
print("CSV:", csv_path)
print("Inventory:", inventory_path)
print("Candidate orbit lines:", orbit_path)

print("\n========== 6. FINAL CHECKS ==========")

assert len(inventory) == len(DOCUMENTS)
assert len(all_observations) > 0
assert json.loads(json_path.read_text())["observations"]

print("All 13 source documents processed.")
print("Observation records extracted.")
print("Audit complete.")
