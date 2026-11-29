"""Time-scale conversion (Astropy). All N-body epochs are Julian Dates in TDB."""
from __future__ import annotations

from datetime import datetime

from astropy.time import Time


def utc_to_jd_tdb(moment: datetime) -> float:
    if moment.tzinfo is None:
        raise ValueError("datetime must be timezone-aware (UTC)")
    return float(Time(moment, scale="utc").tdb.jd)
