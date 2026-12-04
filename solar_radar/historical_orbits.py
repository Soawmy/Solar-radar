"""Parse historical MPC MPEC orbital solutions."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from astropy.time import Time

from solar_radar.config import GM_SUN_AU3_DAY2
from solar_radar.uncertainty import orbital_elements_to_cartesian

NUMBER = r"([-+]?(?:\d+(?:\.\d*)?|\.\d+))"


@dataclass(frozen=True)
class MpcOrbitSolution:
    designation: str
    mpec_code: str
    issue_datetime_utc: datetime
    epoch_tt_jd: float
    mean_anomaly_deg: float
    mean_motion_deg_day: float
    semimajor_axis_au: float
    eccentricity: float
    argument_perihelion_deg: float
    ascending_node_deg: float
    inclination_deg: float

    @property
    def epoch_tdb_jd(self) -> float:
        return float(
            Time(self.epoch_tt_jd, format="jd", scale="tt").tdb.jd
        )

    @property
    def issue_epoch_tdb_jd(self) -> float:
        return float(
            Time(self.issue_datetime_utc, scale="utc").tdb.jd
        )

    @property
    def kepler_mean_motion_deg_day(self) -> float:
        n = math.sqrt(
            GM_SUN_AU3_DAY2 / self.semimajor_axis_au**3
        )
        return math.degrees(n)

    @property
    def mean_motion_difference_deg_day(self) -> float:
        return (
            self.kepler_mean_motion_deg_day
            - self.mean_motion_deg_day
        )

    def heliocentric_state_ecliptic(
        self,
        epoch_jd_tdb: float | None = None,
    ) -> np.ndarray:
        """Convert the published elements to a heliocentric ecliptic state.

        The published mean anomaly belongs to the MPC element epoch.
        We derive its perihelion time and evaluate the same orbit at the
        requested TDB epoch, including epochs before publication.
        """
        a = float(self.semimajor_axis_au)
        e = float(self.eccentricity)

        if (
            not math.isfinite(a)
            or not math.isfinite(e)
            or a <= 0.0
            or not 0.0 <= e < 1.0
        ):
            raise ValueError("MPEC orbit is not a valid elliptic orbit.")

        target_epoch = (
            self.epoch_tdb_jd
            if epoch_jd_tdb is None
            else float(epoch_jd_tdb)
        )

        if not math.isfinite(target_epoch):
            raise ValueError("Requested TDB epoch must be finite.")

        n_rad_day = math.sqrt(GM_SUN_AU3_DAY2 / a**3)
        mean_anomaly_rad = math.radians(
            math.remainder(self.mean_anomaly_deg, 360.0)
        )

        tp_tdb = self.epoch_tdb_jd - mean_anomaly_rad / n_rad_day

        elements = {
            "e": e,
            "q": a * (1.0 - e),
            "tp": tp_tdb,
            "node": self.ascending_node_deg,
            "peri": self.argument_perihelion_deg,
            "i": self.inclination_deg,
        }

        state = np.asarray(
            orbital_elements_to_cartesian(elements, target_epoch),
            dtype=float,
        )

        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("MPEC conversion produced an invalid state.")

        return state


def parse_mpec_orbit_text(text: str) -> MpcOrbitSolution:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("MPEC text is empty.")

    code_match = re.search(
        r"\bMPEC\s+(\d{4}-[A-Z]\d{2})",
        text,
        re.IGNORECASE,
    )
    if not code_match:
        raise ValueError("Could not identify the MPEC code.")

    designation_match = re.search(
        r"\bMPEC\s+\d{4}-[A-Z]\d{2}\s*:\s*([^\r\n]+)",
        text,
        re.IGNORECASE,
    )
    if not designation_match:
        raise ValueError("Could not identify the MPEC designation.")

    issue_match = re.search(
        r"Issued\s+(\d{4})\s+([A-Za-z]{3})\.?\s+"
        r"(\d{1,2}),\s*(\d{2}):(\d{2})\s+UT",
        text,
        re.IGNORECASE,
    )
    if not issue_match:
        raise ValueError("Could not parse MPEC publication time.")

    year, month, day, hour, minute = issue_match.groups()
    issue_datetime = datetime.strptime(
        f"{year} {month} {day} {hour}:{minute}",
        "%Y %b %d %H:%M",
    ).replace(tzinfo=timezone.utc)

    block_match = re.search(
        r"Orbital elements:\s*(.*?)(?:Residuals in seconds)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not block_match:
        raise ValueError("Could not find the orbital-elements block.")

    block = block_match.group(1)

    def number(pattern: str, label: str, group: int = 1) -> float:
        match = re.search(
            pattern,
            block,
            re.IGNORECASE | re.MULTILINE,
        )
        if not match:
            raise ValueError(f"Could not parse orbital element {label}.")
        value = float(match.group(group))
        if not math.isfinite(value):
            raise ValueError(f"Orbital element {label} is not finite.")
        return value

    epoch_tt_jd = number(
        r"\bEpoch\s+.*?\bJDT\s+([0-9]+(?:\.[0-9]+)?)",
        "epoch",
    )

    mean_anomaly = number(
        rf"^\s*M\s+{NUMBER}\s+\(2000\.0\)",
        "mean anomaly",
    )

    paired_n = rf"^\s*n\s+{NUMBER}\s+Peri\.\s+{NUMBER}"
    mean_motion = number(paired_n, "mean motion", 1)
    argument_perihelion = number(paired_n, "argument of perihelion", 2)

    paired_a = rf"^\s*a\s+{NUMBER}\s+Node\s+{NUMBER}"
    semimajor_axis = number(paired_a, "semimajor axis", 1)
    ascending_node = number(paired_a, "ascending node", 2)

    paired_e = rf"^\s*e\s+{NUMBER}\s+Incl\.\s+{NUMBER}"
    eccentricity = number(paired_e, "eccentricity", 1)
    inclination = number(paired_e, "inclination", 2)

    if semimajor_axis <= 0 or not 0 <= eccentricity < 1:
        raise ValueError("MPEC orbit is not a valid elliptic orbit.")

    return MpcOrbitSolution(
        designation=designation_match.group(1).strip(),
        mpec_code=code_match.group(1).upper(),
        issue_datetime_utc=issue_datetime,
        epoch_tt_jd=epoch_tt_jd,
        mean_anomaly_deg=mean_anomaly,
        mean_motion_deg_day=mean_motion,
        semimajor_axis_au=semimajor_axis,
        eccentricity=eccentricity,
        argument_perihelion_deg=argument_perihelion,
        ascending_node_deg=ascending_node,
        inclination_deg=inclination,
    )


def parse_mpec_orbit_file(path: str | Path) -> MpcOrbitSolution:
    source = Path(path)
    return parse_mpec_orbit_text(
        source.read_text(encoding="utf-8", errors="replace")
    )
