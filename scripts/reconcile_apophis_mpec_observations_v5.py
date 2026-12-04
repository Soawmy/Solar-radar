from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"

MPEC_FILE = ROOT / "apophis_all_mpec_observations_v5.json"
MPC_FILE = ROOT / "apophis_mpc_observations.json"

def parse_time(value):
    return datetime.fromisoformat(value.replace("Z", "+00:00"))

def mpc_ra_to_deg(value):
    h, m, s = map(float, value.split())
    return 15.0 * (h + m / 60.0 + s / 3600.0)

def mpc_dec_to_deg(value):
    sign = -1 if value.strip().startswith("-") else 1
    d, m, s = value.strip().replace("+", "").replace("-", "").split()
    return sign * (float(d) + float(m) / 60.0 + float(s) / 3600.0)

def angular_separation_arcsec(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(
        math.radians, (ra1, dec1, ra2, dec2)
    )
    cos_sep = (
        math.sin(dec1) * math.sin(dec2)
        + math.cos(dec1) * math.cos(dec2) * math.cos(ra1 - ra2)
    )
    return math.degrees(math.acos(max(-1.0, min(1.0, cos_sep)))) * 3600.0

def station(value):
    return str(value or "").strip().upper()

def describe(record):
    return {
        "document": record.get("document"),
        "line_number": record.get("line_number"),
        "observation_time_utc": record.get("observation_time_utc"),
        "ra_mpc": record.get("ra_mpc"),
        "dec_mpc": record.get("dec_mpc"),
        "observatory_code": record.get("observatory_code"),
        "discovery_flag": record.get("discovery_flag"),
    }

print("========== 1. LOAD DATA ==========")

if not MPEC_FILE.exists() or not MPC_FILE.exists():
    raise SystemExit("Required input JSON file is missing.")

mpec_data = json.loads(MPEC_FILE.read_text())
api_data = json.loads(MPC_FILE.read_text())

mpec = mpec_data["observations"]
api = api_data if isinstance(api_data, list) else api_data.get("observations", [])

if not mpec or not api:
    raise SystemExit("One of the observation datasets is empty.")

print("MPEC appearances:", len(mpec))
print("Current MPC API records:", len(api))

for record in mpec:
    record["_time"] = parse_time(record["observation_time_utc"])
    record["_ra"] = mpc_ra_to_deg(record["ra_mpc"])
    record["_dec"] = mpc_dec_to_deg(record["dec_mpc"])
    record["_station"] = station(record["observatory_code"])

for record in api:
    try:
        record["_time"] = parse_time(record["obstime"])
        record["_ra"] = float(record["ra"])
        record["_dec"] = float(record["dec"])
        record["_station"] = station(record.get("stn"))
    except (ValueError, TypeError, KeyError):
        record["_time"] = None

print("\n========== 2. TOLERANCE-BASED DUPLICATE AUDIT ==========")

# Same station, within 2 seconds, and within 5 arcseconds.
# This intentionally catches identical measurements published at
# different displayed decimal precision. It does not merge records
# simply because their observation times are close.

parent = list(range(len(mpec)))

def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

def union(a, b):
    ra, rb = find(a), find(b)
    if ra != rb:
        parent[rb] = ra

by_station = defaultdict(list)

for i, record in enumerate(mpec):
    if record["_station"]:
        by_station[record["_station"]].append((record["_time"], i))

candidate_pairs = 0

for code, entries in by_station.items():
    entries.sort()

    for pos, (time_a, idx_a) in enumerate(entries):
        for time_b, idx_b in entries[pos + 1:]:
            dt = abs((time_b - time_a).total_seconds())

            if dt > 2.0:
                break

            a, b = mpec[idx_a], mpec[idx_b]

            if a["document"] == b["document"]:
                continue

            sep = angular_separation_arcsec(
                a["_ra"], a["_dec"], b["_ra"], b["_dec"]
            )

            if sep <= 5.0:
                candidate_pairs += 1
                union(idx_a, idx_b)

clusters_by_root = defaultdict(list)

for i, record in enumerate(mpec):
    clusters_by_root[find(i)].append(record)

duplicate_clusters = []

for records in clusters_by_root.values():
    documents = sorted({r["document"] for r in records})

    if len(documents) > 1:
        duplicate_clusters.append({
            "documents": documents,
            "records": [describe(r) for r in records],
        })

duplicate_clusters.sort(
    key=lambda x: x["records"][0]["observation_time_utc"]
)

print("Candidate cross-document pairs:", candidate_pairs)
print("Repeated-observation clusters:", len(duplicate_clusters))
print("MPEC appearances:", len(mpec))
print("Estimated distinct observations:", len(mpec) - sum(
    len(c["records"]) - 1 for c in duplicate_clusters
))

for cluster in duplicate_clusters[:25]:
    print("\nRepeated observation:")
    for record in cluster["records"]:
        print(
            " ",
            record["document"],
            record["observation_time_utc"],
            record["ra_mpc"],
            record["dec_mpc"],
            "station=" + str(record["observatory_code"]),
        )

print("\n========== 3. RECONCILE WITH CURRENT MPC DATABASE ==========")

# Match current MPC records by station, time and angular position.
# This checks present-day database correspondence, not historical
# publication availability.

api_by_station = defaultdict(list)

for record in api:
    if record["_time"] is not None and record["_station"]:
        api_by_station[record["_station"]].append(record)

for records in api_by_station.values():
    records.sort(key=lambda r: r["_time"])

mpec_api_matches = []
mpec_api_unmatched = []

for record in mpec:
    best = None
    best_score = None

    for candidate in api_by_station.get(record["_station"], []):
        dt = abs(
            (candidate["_time"] - record["_time"]).total_seconds()
        )

        if dt > 20.0:
            continue

        sep = angular_separation_arcsec(
            record["_ra"], record["_dec"],
            candidate["_ra"], candidate["_dec"],
        )

        if sep <= 5.0:
            score = (dt, sep)

            if best_score is None or score < best_score:
                best = candidate
                best_score = score

    if best is None:
        mpec_api_unmatched.append(describe(record))
    else:
        mpec_api_matches.append({
            "mpec": describe(record),
            "api_obsid": best.get("obsid"),
            "api_ref": best.get("ref"),
            "api_obstime": best.get("obstime"),
            "time_difference_seconds": best_score[0],
            "angular_difference_arcsec": best_score[1],
        })

print("MPEC appearances matched to current MPC API:", len(mpec_api_matches))
print("MPEC appearances not matched:", len(mpec_api_unmatched))

print("\nUnmatched MPEC examples:")
for item in mpec_api_unmatched[:15]:
    print(
        " ",
        item["document"],
        item["observation_time_utc"],
        item["ra_mpc"],
        item["dec_mpc"],
        item["observatory_code"],
    )

print("\n========== 4. SPECIAL HISTORICAL CHECKS ==========")

march = [
    r for r in mpec
    if r["observation_time_utc"].startswith("2004-03-15")
]

june = [
    r for r in mpec
    if r["observation_time_utc"].startswith("2004-06-19")
]

api_march = [
    r for r in api
    if str(r.get("obstime", "")).startswith("2004-03-15")
]

api_june = [
    r for r in api
    if str(r.get("obstime", "")).startswith("2004-06-19")
]

print("MPEC March 15 appearances:", len(march))
print("Current API March 15 records:", len(api_march))
print("MPEC June 19 appearances:", len(june))
print("Current API June 19 records:", len(api_june))

print("\nMarch 15 current API records:")
for record in api_march:
    print(
        record.get("obstime"),
        "RA=" + str(record.get("ra")),
        "Dec=" + str(record.get("dec")),
        "ref=" + str(record.get("ref")),
        "station=" + str(record.get("stn")),
        "obsid=" + str(record.get("obsid")),
    )

print("\n========== 5. SAVE RECONCILIATION ==========")

def clean(record):
    return {k: v for k, v in record.items() if not k.startswith("_")}

report = {
    "object": "99942 Apophis / 2004 MN4",
    "matching_policy": {
        "cross_document_duplicate_time_tolerance_seconds": 2.0,
        "cross_document_duplicate_angular_tolerance_arcseconds": 5.0,
        "current_api_match_time_tolerance_seconds": 20.0,
        "current_api_match_angular_tolerance_arcseconds": 5.0,
        "station_must_match": True,
    },
    "mpec_appearance_count": len(mpec),
    "duplicate_cluster_count": len(duplicate_clusters),
    "estimated_distinct_observations": len(mpec) - sum(
        len(c["records"]) - 1 for c in duplicate_clusters
    ),
    "current_api_match_count": len(mpec_api_matches),
    "current_api_unmatched_count": len(mpec_api_unmatched),
    "duplicate_clusters": duplicate_clusters,
    "current_api_matches": mpec_api_matches,
    "current_api_unmatched": mpec_api_unmatched,
    "march_15_mpec_count": len(march),
    "march_15_api_count": len(api_march),
    "june_19_mpec_count": len(june),
    "june_19_api_count": len(api_june),
}

output = ROOT / "apophis_observation_reconciliation_v5.json"
output.write_text(json.dumps(report, indent=2))

print("Report:", output)
print("\n========== 6. FINAL CHECK ==========")

assert report["mpec_appearance_count"] == 268
assert report["march_15_mpec_count"] == 5
assert report["june_19_mpec_count"] == 3

# Known same measurements in Y51 and Y65 should be detected
# despite their slightly different printed decimal precision.
known_pair_found = any(
    {"K04Y60.txt", "K04Y65.txt"}.issubset(set(c["documents"]))
    for c in duplicate_clusters
)

if not known_pair_found:
    raise SystemExit(
        "Expected Y60/Y65 repeated observations were not detected. "
        "Review duplicate tolerances before proceeding."
    )

print("Known Y51/Y65 repeated observations detected.")
print("Reconciliation completed.")
