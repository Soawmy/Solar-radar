from __future__ import annotations

import json
from dataclasses import replace
from email.utils import parsedate_to_datetime
from pathlib import Path

import requests
from astropy.time import Time

import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from solar_radar.historical_orbits import parse_mpec_orbit_file
from solar_radar.mpc_daily_orbits import parse_mpc_daily_orbit_update_line

ROOT = Path.home() / ".cache/solar-radar-assist/historical-backtests"
API = "https://data.minorplanetcenter.net/api/mpecs"

CLASSICAL_CODE = "2004-Y25"
DOU_CODES = ["2004-Y48", "2004-Y51", "2004-Y59", "2004-Y65"]
ALL_CODES = [CLASSICAL_CODE, *DOU_CODES]

print("========== 1. RETRIEVE OFFICIAL PUBLICATION TIMES ==========")

response = requests.get(
    API,
    json={"terms": ALL_CODES},
    timeout=60,
    headers={"Accept": "application/json"},
)
response.raise_for_status()

results = response.json().get("results", {})
publication_records = {}

for entries in results.values():
    if not isinstance(entries, list):
        continue
    for item in entries:
        code = item.get("fullname")
        if code in ALL_CODES:
            publication_records[code] = item

missing = sorted(set(ALL_CODES) - set(publication_records))
if missing:
    raise RuntimeError(f"MPC API did not return publication times for {missing}")

publication_times = {
    code: parsedate_to_datetime(record["pubdate"])
    for code, record in publication_records.items()
}

for code in ALL_CODES:
    print(code, publication_times[code].isoformat())

print("\n========== 2. PARSE CLASSICAL MPEC ORBIT ==========")

classical_path = ROOT / "K04Y25.txt"
classical = parse_mpec_orbit_file(classical_path)

api_time = publication_times[CLASSICAL_CODE]
difference = abs(
    (classical.issue_datetime_utc - api_time).total_seconds()
)
if difference > 60:
    raise RuntimeError(
        f"Y25 header/API publication times differ by {difference} seconds"
    )

classical = replace(classical, issue_datetime_utc=api_time)

records = [{
    "mpec_code": classical.mpec_code,
    "source_document": classical_path.name,
    "source_format": "Classical MPEC orbital-elements block",
    "issue_datetime_utc": classical.issue_datetime_utc.isoformat(),
    "issue_time_source": "MPC MPECs API",
    "epoch_tt_jd": classical.epoch_tt_jd,
    "epoch_tt_iso": Time(
        classical.epoch_tt_jd, format="jd", scale="tt"
    ).isot,
    "elements": {
        "mean_anomaly_deg": classical.mean_anomaly_deg,
        "mean_motion_deg_day": classical.mean_motion_deg_day,
        "mean_motion_source": "Published in MPEC",
        "argument_perihelion_deg": classical.argument_perihelion_deg,
        "ascending_node_deg": classical.ascending_node_deg,
        "inclination_deg": classical.inclination_deg,
        "eccentricity": classical.eccentricity,
        "semimajor_axis_au": classical.semimajor_axis_au,
    },
}]

print("Y25 parsed successfully.")

print("\n========== 3. PARSE FOUR DAILY ORBIT UPDATES ==========")

for code in DOU_CODES:
    suffix = code.split("-")[1]
    path = ROOT / f"K04{suffix}.txt"

    if not path.is_file():
        raise FileNotFoundError(path)

    text = path.read_text(errors="replace")
    matches = []

    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) >= 12 and tokens[0] == "K04M04N":
            try:
                parsed = parse_mpc_daily_orbit_update_line(
                    line,
                    mpec_code=code,
                    issue_datetime_utc=publication_times[code],
                )
            except ValueError:
                continue
            matches.append(parsed)

    if len(matches) != 1:
        raise RuntimeError(
            f"{code}: expected exactly one Apophis orbit row, "
            f"found {len(matches)}"
        )

    item = matches[0]
    orbit = item.to_orbit_solution()

    record = {
        "mpec_code": code,
        "source_document": path.name,
        "source_format": "MPC Daily Orbit Update compact orbit table",
        "issue_datetime_utc": item.issue_datetime_utc.isoformat(),
        "issue_time_source": "MPC MPECs API",
        "packed_designation": item.packed_designation,
        "packed_epoch": item.packed_epoch,
        "epoch_tt_jd": item.epoch_tt_jd,
        "epoch_tt_iso": Time(
            item.epoch_tt_jd, format="jd", scale="tt"
        ).isot,
        "absolute_magnitude": item.absolute_magnitude,
        "slope_parameter": item.slope_parameter,
        "opposition_count": item.opposition_count,
        "orbit_flag": item.orbit_flag,
        "elements": {
            "mean_anomaly_deg": item.mean_anomaly_deg,
            "mean_motion_deg_day": item.derived_mean_motion_deg_day,
            "mean_motion_source": item.mean_motion_source,
            "argument_perihelion_deg": item.argument_perihelion_deg,
            "ascending_node_deg": item.ascending_node_deg,
            "inclination_deg": item.inclination_deg,
            "eccentricity": item.eccentricity,
            "semimajor_axis_au": item.semimajor_axis_au,
        },
        "source_line": item.source_line,
    }

    records.append(record)
    print(
        code,
        "published", item.issue_datetime_utc.isoformat(),
        "a=", item.semimajor_axis_au,
        "e=", item.eccentricity,
    )

records.sort(key=lambda item: item["issue_datetime_utc"])

print("\n========== 4. VERIFY CHRONOLOGY AND EPOCHS ==========")

if [record["mpec_code"] for record in records] != ALL_CODES:
    raise RuntimeError("Orbit solutions are missing or out of publication order.")

epochs = {round(record["epoch_tt_jd"], 7) for record in records}
if len(epochs) != 1:
    raise RuntimeError(f"Unexpected element epochs: {epochs}")

catalogue = {
    "object": "99942 Apophis / 2004 MN4",
    "description": (
        "Published historical orbit solutions recovered from one classical "
        "MPEC and four Daily Orbit Updates. Other object-specific MPECs in "
        "the source collection publish observations but not a separate "
        "orbital-elements solution in the extracted text."
    ),
    "source": "Minor Planet Center MPEC archive and MPECs API",
    "solution_count": len(records),
    "solutions": records,
}

output = ROOT / "apophis_historical_orbit_catalogue_v5.json"
output.write_text(json.dumps(catalogue, indent=2))

print("\n========== 5. CATALOGUE ==========")
for record in records:
    print(
        record["mpec_code"],
        record["issue_datetime_utc"],
        record["epoch_tt_jd"],
        record["elements"]["semimajor_axis_au"],
        record["elements"]["eccentricity"],
    )

print("\nJSON:", output)
assert output.is_file() and output.stat().st_size > 0
print("Five historical orbit solutions verified.")
