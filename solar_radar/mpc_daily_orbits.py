from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime, timezone

from astropy.time import Time

from solar_radar.historical_orbits import (
    GM_SUN_AU3_DAY2,
    MpcOrbitSolution,
)

CENTURIES = {"I": 1800, "J": 1900, "K": 2000}
MONTH_CODES = {
    **{str(i): i for i in range(1, 10)},
    "A": 10, "B": 11, "C": 12,
}


def _decode_day(code: str) -> int:
    if code in "123456789":
        return int(code)
    if "A" <= code <= "V":
        return ord(code) - ord("A") + 10
    raise ValueError(f"Invalid packed MPC day code: {code}")


def unpack_mpc_epoch_tt(packed: str) -> datetime:
    """Decode a five-character MPC packed epoch into a naive TT datetime."""
    if not isinstance(packed, str):
        raise ValueError("Packed epoch must be a string.")

    packed = packed.strip().upper()

    if len(packed) != 5:
        raise ValueError(f"Invalid packed MPC epoch: {packed!r}")

    century_code, year_digits, month_code, day_code = (
        packed[0], packed[1:3], packed[3], packed[4]
    )

    if century_code not in CENTURIES:
        raise ValueError(f"Invalid packed MPC century: {century_code}")

    if not year_digits.isdigit():
        raise ValueError(f"Invalid packed MPC year: {year_digits}")

    if month_code not in MONTH_CODES:
        raise ValueError(f"Invalid packed MPC month: {month_code}")

    year = CENTURIES[century_code] + int(year_digits)
    month = MONTH_CODES[month_code]
    day = _decode_day(day_code)

    try:
        return datetime(year, month, day)
    except ValueError as exc:
        raise ValueError(f"Invalid packed MPC epoch: {packed}") from exc


@dataclass(frozen=True)
class MpcDailyOrbitUpdateSolution:
    designation: str
    packed_designation: str
    mpec_code: str
    issue_datetime_utc: datetime
    packed_epoch: str
    epoch_tt_jd: float
    absolute_magnitude: float
    slope_parameter: float
    mean_anomaly_deg: float
    argument_perihelion_deg: float
    ascending_node_deg: float
    inclination_deg: float
    eccentricity: float
    semimajor_axis_au: float
    opposition_count: int
    orbit_flag: str
    derived_mean_motion_deg_day: float
    source_line: str

    @property
    def mean_motion_source(self) -> str:
        return "Kepler-derived from rounded published semimajor axis"

    def to_orbit_solution(self) -> MpcOrbitSolution:
        return MpcOrbitSolution(
            designation=self.designation,
            mpec_code=self.mpec_code,
            issue_datetime_utc=self.issue_datetime_utc,
            epoch_tt_jd=self.epoch_tt_jd,
            mean_anomaly_deg=self.mean_anomaly_deg,
            mean_motion_deg_day=self.derived_mean_motion_deg_day,
            semimajor_axis_au=self.semimajor_axis_au,
            eccentricity=self.eccentricity,
            argument_perihelion_deg=self.argument_perihelion_deg,
            ascending_node_deg=self.ascending_node_deg,
            inclination_deg=self.inclination_deg,
        )


def parse_mpc_daily_orbit_update_line(
    line: str,
    *,
    mpec_code: str,
    issue_datetime_utc: datetime,
) -> MpcDailyOrbitUpdateSolution:
    """Parse an Apophis row from an MPC Daily Orbit Update summary table."""
    tokens = line.split()

    if len(tokens) < 12:
        raise ValueError("Daily Orbit Update row has too few fields.")

    if tokens[0] != "K04M04N":
        raise ValueError("Row is not the packed Apophis designation K04M04N.")

    if not re.fullmatch(r"2004-Y\d{2}", mpec_code):
        raise ValueError(f"Invalid MPEC code: {mpec_code}")

    if (
        issue_datetime_utc.tzinfo is None
        or issue_datetime_utc.utcoffset() is None
    ):
        raise ValueError("Publication timestamp must be timezone-aware.")

    def number(index: int, label: str) -> float:
        try:
            value = float(tokens[index])
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Invalid DOU field {label}.") from exc

        if not math.isfinite(value):
            raise ValueError(f"DOU field {label} is not finite.")

        return value

    packed_epoch = tokens[3]
    epoch_datetime = unpack_mpc_epoch_tt(packed_epoch)
    epoch_jd = float(Time(epoch_datetime, scale="tt").jd)

    absolute_magnitude = number(1, "H")
    slope_parameter = number(2, "G")
    mean_anomaly = number(4, "M")
    perihelion = number(5, "argument of perihelion")
    node = number(6, "ascending node")
    inclination = number(7, "inclination")
    eccentricity = number(8, "eccentricity")
    semimajor_axis = number(9, "semimajor axis")

    try:
        opposition_count = int(tokens[10])
    except (ValueError, IndexError) as exc:
        raise ValueError("Invalid DOU opposition count.") from exc

    orbit_flag = tokens[11]

    if (
        semimajor_axis <= 0
        or not 0 <= eccentricity < 1
        or not 0 <= inclination <= 180
        or not 0 <= mean_anomaly < 360
        or not 0 <= perihelion < 360
        or not 0 <= node < 360
        or opposition_count < 1
    ):
        raise ValueError("Daily Orbit Update elements are outside valid ranges.")

    # The abbreviated DOU table has a but does not publish n.
    # This derived value is explicitly distinguished from a source value.
    mean_motion = math.degrees(
        math.sqrt(GM_SUN_AU3_DAY2 / semimajor_axis**3)
    )

    return MpcDailyOrbitUpdateSolution(
        designation="2004 MN4",
        packed_designation=tokens[0],
        mpec_code=mpec_code,
        issue_datetime_utc=issue_datetime_utc.astimezone(timezone.utc),
        packed_epoch=packed_epoch,
        epoch_tt_jd=epoch_jd,
        absolute_magnitude=absolute_magnitude,
        slope_parameter=slope_parameter,
        mean_anomaly_deg=mean_anomaly,
        argument_perihelion_deg=perihelion,
        ascending_node_deg=node,
        inclination_deg=inclination,
        eccentricity=eccentricity,
        semimajor_axis_au=semimajor_axis,
        opposition_count=opposition_count,
        orbit_flag=orbit_flag,
        derived_mean_motion_deg_day=mean_motion,
        source_line=line.rstrip(),
    )
