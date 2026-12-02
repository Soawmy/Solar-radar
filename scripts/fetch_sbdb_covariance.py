"""Fetch and archive JPL SBDB orbital covariance for selected objects."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from solar_radar.sbdb import get_orbital_covariance

BASE = Path.home() / ".cache" / "solar-radar-assist" / "sbdb"


def main():
    designations = sys.argv[1:] or ["99942", "101955"]
    BASE.mkdir(parents=True, exist_ok=True)

    for designation in designations:
        print(f"\n========== {designation} ==========")

        result = get_orbital_covariance(designation)

        if not result.ok:
            raise RuntimeError(f"{designation}: {result.message}")

        covariance = result.data

        record = {
            "designation": covariance.designation,
            "covariance_epoch_jd_tdb": covariance.epoch_jd_tdb,
            "orbit_epoch_jd_tdb": covariance.orbit_epoch_jd_tdb,
            "elements_epoch_jd_tdb": covariance.elements_epoch_jd_tdb,
            "labels": list(covariance.labels),
            "covariance_matrix": covariance.matrix.tolist(),
            "elements": [
                {"name": name, "value": value, "units": units}
                for name, value, units in covariance.elements
            ],
            "model_parameters": [
                {
                    "name": name,
                    "value": value,
                    "sigma": sigma,
                    "units": units,
                    "kind": kind,
                }
                for name, value, sigma, units, kind
                in covariance.model_parameters
            ],
            "solution_date": covariance.solution_date,
            "planetary_ephemeris": covariance.planetary_ephemeris,
            "small_body_ephemeris": covariance.small_body_ephemeris,
            "first_observation": covariance.first_observation,
            "last_observation": covariance.last_observation,
            "data_arc_days": covariance.data_arc_days,
            "observation_count": covariance.observation_count,
            "orbit_id": covariance.orbit_id,
        }

        path = BASE / f"{designation}_covariance.json"
        path.write_text(json.dumps(record, indent=2))

        print(result.message)
        print("Labels:", ", ".join(covariance.labels))
        print("Matrix shape:", covariance.matrix.shape)
        print("Covariance epoch:", covariance.epoch_jd_tdb)
        print("Orbit epoch:", covariance.orbit_epoch_jd_tdb)
        print("1-sigma values:")

        for label, variance in zip(
            covariance.labels,
            covariance.matrix.diagonal(),
        ):
            print(f"  {label:8s} {variance ** 0.5:.12g}")

        print("Planetary ephemeris:", covariance.planetary_ephemeris)
        print("Small-body ephemeris:", covariance.small_body_ephemeris)
        print("Observations:", covariance.observation_count)
        print("Saved:", path)


if __name__ == "__main__":
    main()
