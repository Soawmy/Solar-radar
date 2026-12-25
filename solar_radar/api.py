"""Thin HTTP adapter for the existing Solar Radar scientific modules.

This module deliberately contains no orbital mechanics. It delegates every
calculation and data retrieval operation to the existing solar_radar package.
"""
from __future__ import annotations

import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import asdict
from math import ceil
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
from astropy.time import Time
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from solar_radar import backtesting, encounters, horizons, prediction, sbdb
from solar_radar.config import (
    AU_KM,
    DEFAULT_ENGINE,
    DEFAULT_INTEGRATOR,
    DEFAULT_PHYSICS_MODEL,
    DEFAULT_PERTURBERS,
    FRAME,
    INTEGRATORS,
    NonGravitationalProvenance,
    PHYSICS_MODELS,
    SECONDS_PER_DAY,
    load_object_nongrav_parameters,
)
from solar_radar.models import SimulationConfig
from solar_radar.sources.nasa import fetch_close_approach_reference

API_VERSION = "1.0.0"
MAX_OUTPUT_SAMPLES = 250_000
MAX_VISUALIZATION_SAMPLES = 20_000
MAX_BACKTEST_CHECKPOINTS = 50
MAX_HORIZON_DAYS = 36_525.0
MAX_RETAINED_RESULTS = 64
RESULT_TTL_SECONDS = 30 * 60
MAX_RETAINED_RESULT_BYTES = 256 * 1024 * 1024
MAX_CONCURRENT_EXPENSIVE_REQUESTS = 2
MAX_RATE_LIMIT_CLIENTS = 4096

app = FastAPI(title="Solar Radar API", version=API_VERSION)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        x.strip()
        for x in os.getenv(
            "SOLAR_RADAR_CORS_ORIGINS",
            "http://localhost:3000,http://127.0.0.1:3000",
        ).split(",")
        if x.strip()
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

_predictions: OrderedDict[str, dict] = OrderedDict()
_backtests: OrderedDict[str, dict] = OrderedDict()
_retained_result_bytes = 0
_result_lock = threading.Lock()
_expensive_request_slots = threading.BoundedSemaphore(MAX_CONCURRENT_EXPENSIVE_REQUESTS)
_request_timestamps: dict[str, list[float]] = {}
_request_lock = threading.Lock()
RATE_LIMIT_WINDOW_SECONDS = 60.0
RATE_LIMIT_MAX_REQUESTS = 30


@app.middleware("http")
async def bounded_request_rate_limit(request, call_next):
    if request.url.path == "/api/v1/health":
        return await call_next(request)
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _request_lock:
        stale_clients = [
            name
            for name, values in _request_timestamps.items()
            if not values or now - values[-1] >= RATE_LIMIT_WINDOW_SECONDS
        ]
        for name in stale_clients:
            _request_timestamps.pop(name, None)
        if client not in _request_timestamps and len(_request_timestamps) >= MAX_RATE_LIMIT_CLIENTS:
            oldest_client = min(
                _request_timestamps,
                key=lambda name: _request_timestamps[name][-1],
            )
            _request_timestamps.pop(oldest_client, None)
        timestamps = _request_timestamps.setdefault(client, [])
        timestamps[:] = [value for value in timestamps if now - value < RATE_LIMIT_WINDOW_SECONDS]
        if len(timestamps) >= RATE_LIMIT_MAX_REQUESTS:
            retry_after = max(
                1,
                ceil(RATE_LIMIT_WINDOW_SECONDS - (now - timestamps[0])),
            )
            return JSONResponse(
                status_code=429,
                content={"detail": "Request rate limit exceeded. Retry shortly."},
                headers={"Retry-After": str(retry_after)},
            )
        timestamps.append(now)
    return await call_next(request)


class PredictionRequest(BaseModel):
    designation: str = Field(min_length=1, max_length=128)
    epoch_utc: datetime
    horizon_days: float = Field(gt=0, le=MAX_HORIZON_DAYS)
    output_step_days: float = Field(gt=0, le=30)
    engine: Literal["assist", "rebound"] = DEFAULT_ENGINE
    integrator: str = DEFAULT_INTEGRATOR
    physics_mode: Literal["newtonian", "gr_full"] = DEFAULT_PHYSICS_MODEL
    perturbers: list[str] = Field(default_factory=lambda: list(DEFAULT_PERTURBERS))
    non_gravitational_parameters: tuple[float, float, float] | None = None


class BacktestRequest(BaseModel):
    designation: str = Field(min_length=1, max_length=128)
    start_epoch_utc: datetime
    horizon_days: float = Field(gt=0, le=MAX_HORIZON_DAYS)
    checkpoint_step_days: float = Field(ge=0.01, le=MAX_HORIZON_DAYS)
    engine: Literal["assist", "rebound"] = "assist"
    integrator: str = "ias15"
    physics_mode: Literal["newtonian", "gr_full"] = "newtonian"
    perturbers: list[str] = Field(default_factory=lambda: list(DEFAULT_PERTURBERS))
    non_gravitational_parameters: tuple[float, float, float] | None = None


def _utc_aware(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _record_memory_bytes(item: dict) -> int:
    size = sys.getsizeof(item) + sys.getsizeof(item["payload_json"])
    output = item.get("output")
    if output is None:
        return size
    size += sys.getsizeof(output)
    for name in ("target_trajectories", "perturber_trajectories"):
        trajectories = getattr(output, name, None) or []
        size += sys.getsizeof(trajectories)
        for trajectory in trajectories:
            size += sys.getsizeof(trajectory) + sys.getsizeof(trajectory.designation)
            for attribute in ("times_jd_tdb", "positions_au", "velocities_au_per_day"):
                array = getattr(trajectory, attribute)
                size += sys.getsizeof(array) + int(array.nbytes)
    return size


def _drop_retained_result(collection: OrderedDict, key: str) -> None:
    global _retained_result_bytes
    item = collection.pop(key, None)
    if item is not None:
        _retained_result_bytes -= item["retained_bytes"]


def _evict_oldest_result() -> None:
    if not _predictions and not _backtests:
        return
    if not _backtests or (
        _predictions
        and next(iter(_predictions.values()))["_stored_at_monotonic"]
        <= next(iter(_backtests.values()))["_stored_at_monotonic"]
    ):
        _drop_retained_result(_predictions, next(iter(_predictions)))
    else:
        _drop_retained_result(_backtests, next(iter(_backtests)))


def _store_result(
    collection: OrderedDict,
    key: str,
    payload: dict,
    *,
    output=None,
) -> None:
    global _retained_result_bytes
    payload_json = json.dumps(payload, separators=(",", ":"), allow_nan=False).encode("utf-8")
    stored = {
        "payload_json": payload_json,
        "output": output,
        "_stored_at_monotonic": time.monotonic(),
    }
    stored["retained_bytes"] = _record_memory_bytes(stored)
    if stored["retained_bytes"] > MAX_RETAINED_RESULT_BYTES:
        raise HTTPException(
            status_code=413,
            detail=(
                "This result exceeds the API's total retained-result memory budget "
                "and cannot be retrieved later."
            ),
        )

    _cleanup_result_storage()
    with _result_lock:
        while (
            len(_predictions) + len(_backtests) >= MAX_RETAINED_RESULTS
            or _retained_result_bytes + stored["retained_bytes"] > MAX_RETAINED_RESULT_BYTES
        ):
            _evict_oldest_result()
        collection[key] = stored
        _retained_result_bytes += stored["retained_bytes"]


def _cleanup_result_storage() -> None:
    global _retained_result_bytes
    now = time.monotonic()
    with _result_lock:
        for collection in (_predictions, _backtests):
            expired = [
                key
                for key, item in collection.items()
                if now - item["_stored_at_monotonic"] > RESULT_TTL_SECONDS
            ]
            for key in expired:
                _drop_retained_result(collection, key)
        while (
            len(_predictions) + len(_backtests) > MAX_RETAINED_RESULTS
            or _retained_result_bytes > MAX_RETAINED_RESULT_BYTES
        ):
            _evict_oldest_result()


def _retained_result(collection: OrderedDict, key: str) -> dict | None:
    _cleanup_result_storage()
    with _result_lock:
        return collection.get(key)


def _jd_tdb(value: datetime) -> float:
    return float(Time(_utc_aware(value), scale="utc").tdb.jd)


def _jd_to_utc(value: float) -> str:
    return Time(float(value), format="jd", scale="tdb").utc.isot + "Z"


def _nongrav_for_request(
    designation: str,
    engine: str,
    explicitly_requested: tuple[float, float, float] | None,
) -> tuple[tuple[float, float, float], dict, NonGravitationalProvenance | None]:
    if engine == "rebound":
        if explicitly_requested is not None and any(explicitly_requested):
            raise HTTPException(
                status_code=422,
                detail="REBOUND does not implement non-gravitational forces.",
            )
        return (0.0, 0.0, 0.0), {
            "available": False,
            "active": False,
            "reason": "REBOUND does not implement A1/A2/A3 non-gravitational forces.",
        }, None

    parameter_set, metadata = load_object_nongrav_parameters(designation)
    if explicitly_requested is not None:
        if parameter_set is None:
            raise HTTPException(
                status_code=422,
                detail=metadata.get("reason", "No validated parameters are available for this object."),
            )
        if tuple(explicitly_requested) != parameter_set.values_au_day2:
            raise HTTPException(
                status_code=422,
                detail="Only the validated object-specific JPL SBDB parameter set is accepted.",
            )
    if parameter_set is None:
        return (0.0, 0.0, 0.0), {
            **metadata,
            "active": False,
        }, None
    return parameter_set.values_au_day2, {
        **metadata,
        "active": any(parameter_set.values_au_day2),
    }, parameter_set


def _xyz(values) -> dict[str, float]:
    return {"x": float(values[0]), "y": float(values[1]), "z": float(values[2])}


def _interpolate_vector(trajectory, epoch_jd_tdb: float, values: np.ndarray) -> np.ndarray:
    times = np.asarray(trajectory.times_jd_tdb, dtype=float)
    if times.ndim != 1 or values.shape != (len(times), 3):
        raise HTTPException(status_code=502, detail="A numerical trajectory contains invalid interpolation data.")

    if len(times) == 1:
        if not math.isclose(float(times[0]), epoch_jd_tdb, rel_tol=0.0, abs_tol=1e-10):
            raise HTTPException(status_code=502, detail="A numerical trajectory has no sample at the requested epoch.")
        return values[0].copy()

    right = int(np.searchsorted(times, epoch_jd_tdb, side="left"))
    if right == 0:
        if not math.isclose(float(times[0]), epoch_jd_tdb, rel_tol=0.0, abs_tol=1e-10):
            raise HTTPException(status_code=502, detail="A requested epoch falls outside an available trajectory.")
        return values[0].copy()
    if right == len(times):
        if not math.isclose(float(times[-1]), epoch_jd_tdb, rel_tol=0.0, abs_tol=1e-10):
            raise HTTPException(status_code=502, detail="A requested epoch falls outside an available trajectory.")
        return values[-1].copy()

    left = right - 1
    left_time = float(times[left])
    span = float(times[right] - times[left])
    if span <= 0:
        raise HTTPException(status_code=502, detail="A numerical trajectory has non-increasing timestamps.")
    alpha = (epoch_jd_tdb - left_time) / span
    return values[left] + alpha * (values[right] - values[left])


def _sample_vector_at_times(
    source_times: np.ndarray,
    source_values: np.ndarray,
    target_times: np.ndarray,
) -> np.ndarray:
    source_times = np.asarray(source_times, dtype=float)
    source_values = np.asarray(source_values, dtype=float)
    if source_times.ndim != 1 or source_values.shape != (len(source_times), 3):
        raise HTTPException(status_code=502, detail="A numerical trajectory contains invalid vector data.")
    if len(source_times) == 0:
        raise HTTPException(status_code=502, detail="A numerical trajectory is empty.")

    if len(source_times) == len(target_times) and np.array_equal(source_times, target_times):
        return source_values

    if len(source_times) == 1:
        out = np.empty((len(target_times), 3), dtype=float)
        if np.all(np.isclose(target_times, source_times[0], rtol=0.0, atol=1e-10)):
            out[:] = source_values[0]
            return out
        raise HTTPException(status_code=502, detail="A numerical trajectory cannot be matched to the target timestamps.")

    if np.any(np.diff(source_times) <= 0):
        raise HTTPException(status_code=502, detail="A numerical trajectory has non-increasing timestamps.")
    if target_times[0] < source_times[0] - 1e-10 or target_times[-1] > source_times[-1] + 1e-10:
        raise HTTPException(status_code=502, detail="A requested epoch falls outside an available trajectory.")

    right = np.searchsorted(source_times, target_times, side="left")
    exact_left = target_times == source_times[np.minimum(right, len(source_times) - 1)]
    right = np.clip(right, 1, len(source_times) - 1)
    left = right - 1
    spans = source_times[right] - source_times[left]
    alphas = (target_times - source_times[left]) / spans
    out = source_values[left] + alphas[:, None] * (source_values[right] - source_values[left])
    if np.any(exact_left):
        exact_indices = np.minimum(np.searchsorted(source_times, target_times[exact_left], side="left"), len(source_times) - 1)
        out[exact_left] = source_values[exact_indices]
    return out


def _build_prediction_payload(designation: str, engine: str, config: SimulationConfig, output, epoch_utc: datetime) -> dict:
    if not output.target_trajectories:
        raise HTTPException(status_code=502, detail="The numerical engine returned no target trajectory.")

    target = output.target_trajectories[0]
    if target.designation.casefold() != designation.strip().casefold():
        raise HTTPException(status_code=502, detail="The numerical engine returned a different target designation.")

    times = np.asarray(target.times_jd_tdb, dtype=float)
    target_positions = np.asarray(target.positions_au, dtype=float)
    target_velocities = np.asarray(target.velocities_au_per_day, dtype=float)
    if times.ndim != 1 or len(times) < 2 or target_positions.shape != (len(times), 3) or target_velocities.shape != (len(times), 3):
        raise HTTPException(status_code=502, detail="The numerical engine returned an invalid target trajectory shape.")

    perturbers = list(output.perturber_trajectories or [])
    sun = next((item for item in perturbers if item.designation.strip().casefold() == "sun"), None)
    if sun is None:
        raise HTTPException(status_code=502, detail="The simulation did not return a Sun trajectory; a Sun-relative scene cannot be constructed safely.")

    sun_positions = np.asarray(sun.positions_au, dtype=float)
    sun_velocities = np.asarray(sun.velocities_au_per_day, dtype=float)
    sun_times = np.asarray(sun.times_jd_tdb, dtype=float)
    sun_positions_display = _sample_vector_at_times(sun_times, sun_positions, times)
    sun_velocities_display = _sample_vector_at_times(
        sun_times,
        sun_velocities,
        times,
    )

    perturber_vectors: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for item in perturbers:
        name = item.designation.strip()
        if name.casefold() == "sun":
            continue
        item_times = np.asarray(item.times_jd_tdb, dtype=float)
        item_positions = np.asarray(item.positions_au, dtype=float)
        perturber_vectors[name] = (
            _sample_vector_at_times(item_times, item_positions, times),
            item_positions,
        )

    if len(times) > MAX_VISUALIZATION_SAMPLES:
        output_indices = np.unique(
            np.linspace(0, len(times) - 1, MAX_VISUALIZATION_SAMPLES, dtype=int)
        )
    else:
        output_indices = np.arange(len(times), dtype=int)

    samples = []
    utc_values = Time(times, format="jd", scale="tdb").utc.isot
    for index in output_indices:
        epoch = float(times[index])
        sun_pos = sun_positions_display[index]
        sun_vel = sun_velocities_display[index]
        target_pos_rel = target_positions[index] - sun_pos
        target_vel_rel_km_s = (target_velocities[index] - sun_vel) * AU_KM / SECONDS_PER_DAY

        planetary: dict[str, dict[str, float]] = {"Sun": {"x": 0.0, "y": 0.0, "z": 0.0}}
        for item in perturbers:
            name = item.designation.strip()
            if name.casefold() == "sun":
                continue
            item_pos = perturber_vectors[name][0][index]
            planetary[name] = _xyz(item_pos - sun_pos)

        samples.append({
            "time_utc": str(utc_values[index]) + "Z",
            "jd_tdb": float(epoch),
            "target_position_au": _xyz(target_pos_rel),
            "target_velocity_km_s": {
                "vx": float(target_vel_rel_km_s[0]),
                "vy": float(target_vel_rel_km_s[1]),
                "vz": float(target_vel_rel_km_s[2]),
            },
            "planetary_positions_au": planetary,
        })

    if config.non_gravitational_provenance is not None:
        nongrav_provenance = {
            **asdict(config.non_gravitational_provenance),
            "active": any(config.non_gravitational_parameters),
        }
    elif engine == "rebound":
        nongrav_provenance = {
            "active": False,
            "reason": "REBOUND does not implement A1/A2/A3 non-gravitational forces.",
        }
    else:
        nongrav_provenance = {
            "active": False,
            "reason": "No validated object-specific non-gravitational parameters were loaded.",
        }
    created = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    prediction_id = str(uuid.uuid4())
    display_frame = f"{target.frame}; display vectors translated to Sun-relative coordinates"
    payload = {
        "prediction_id": prediction_id,
        "designation": designation.strip(),
        "full_name": designation.strip(),
        "engine": engine,
        "status": "completed",
        "created_at_utc": created,
        "coordinate_frame": display_frame,
        "origin": "Sun-relative display, translated from Solar System barycentric states",
        "time_scale": "TDB",
        "position_unit": "AU",
        "velocity_unit": "km/s",
        "data_source": "JPL Horizons initial state + JPL ASSIST" if engine == "assist" else "JPL Horizons initial state + REBOUND",
        "configuration": {
            "integrator": config.integrator,
            "physics_mode": config.physics_model,
            "perturbers": list(config.perturbers) if engine == "rebound" else None,
            "ephemeris_source": "JPL ephemeris files" if engine == "assist" else None,
            "horizon_days": float(config.horizon_days),
            "output_step_days": float(config.output_step_days),
            "epoch_utc": _utc_aware(epoch_utc).isoformat().replace("+00:00", "Z"),
            "non_gravitational_parameters": {
                "A1": config.non_gravitational_parameters[0],
                "A2": config.non_gravitational_parameters[1],
                "A3": config.non_gravitational_parameters[2],
                "units": "AU/day^2",
                "provenance": nongrav_provenance,
            },
        },
        "samples": samples,
        "warnings": [
            "Planet and target coordinates are displayed relative to the simulated Sun state. Stored numerical integration states remain in the stated barycentric frame.",
            "The payload is visualization-resampled to at most 20,000 samples; local encounter calculations use the complete simulation trajectory.",
        ],
        "is_demo": False,
    }
    _store_result(_predictions, prediction_id, payload, output=output)
    return payload


def _state_service(name: str, category: str, state: str, detail: str, version=None, endpoint=None) -> dict:
    return {
        "id": name.lower().replace(" ", "-"),
        "name": name,
        "category": category,
        "state": state,
        "version": version,
        "detail": detail,
        "endpoint_or_file": endpoint,
        "last_checked_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


def _assist_environment() -> tuple[bool, str, str | None]:
    python = Path(os.getenv("SOLAR_RADAR_ASSIST_PYTHON", str(Path.home() / ".venvs" / "solar-radar-assist" / "bin" / "python"))).expanduser()
    if not python.is_file():
        return False, f"ASSIST worker interpreter not found at {python}", None
    try:
        probe = subprocess.run(
            [str(python), "-c", "import assist, rebound; print('ASSIST', getattr(assist, '__version__', 'installed')); print('REBOUND', rebound.__version__)"] ,
            capture_output=True, text=True, timeout=8, check=True,
        )
        return True, probe.stdout.strip().replace("\n", "; "), str(python)
    except Exception as exc:
        return False, f"ASSIST environment probe failed: {exc}", str(python)


def _ephemeris_files() -> list[Path]:
    base = Path(os.getenv("SOLAR_RADAR_ASSIST_EPHEMERIS_DIR", str(Path.home() / ".cache" / "solar-radar-assist" / "ephemeris"))).expanduser()
    candidates = [
        Path(os.getenv("SOLAR_RADAR_ASSIST_PLANET_FILE", str(base / "linux_p1550p2650.440"))).expanduser(),
        Path(os.getenv("SOLAR_RADAR_ASSIST_ASTEROID_FILE", str(base / "sb441-n16.bsp"))).expanduser(),
    ]
    return candidates


@app.get("/api/v1/health")
def health() -> dict:
    return {
        "status": "ok",
        "service_name": "Solar Radar Python API",
        "api_version": API_VERSION,
        "timestamp_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
    }


@app.get("/api/v1/system/status")
def system_status() -> dict:
    services = []
    services.append(_state_service("Python Backend", "backend", "connected", "Solar Radar API is responding.", platform.python_version()))
    try:
        import rebound
        rebound_version = getattr(rebound, "__version__", "installed")
        services.append(_state_service("REBOUND", "engine", "available", "REBOUND imported successfully in the main Python environment.", rebound_version))
    except Exception as exc:
        services.append(_state_service("REBOUND", "engine", "unavailable", str(exc)))

    assist_ok, assist_detail, assist_python = _assist_environment()
    services.append(_state_service("ASSIST", "engine", "available" if assist_ok else "unavailable", assist_detail, endpoint=assist_python))

    files = _ephemeris_files()
    file_details = []
    for path in files:
        file_details.append(f"{path.name}: {path.stat().st_size:,} bytes" if path.is_file() else f"missing: {path}")
    eph_ok = all(path.is_file() for path in files)
    services.append(_state_service("ASSIST ephemerides", "ephemeris", "available" if eph_ok else "unavailable", "; ".join(file_details), endpoint=str(files[0].parent)))

    services.extend([
        _state_service("JPL Horizons", "data_source", "unknown", "Connectivity is checked when an object is resolved or a prediction is requested."),
        _state_service("JPL SBDB", "data_source", "unknown", "Connectivity is checked when object covariance is requested."),
        _state_service("JPL CAD", "data_source", "unknown", "Connectivity is checked when reference encounters are requested."),
    ])
    return {
        "backend_connection": "connected",
        "checked_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "python_version": platform.python_version(),
        "environment": "Solar Radar Codespaces runtime",
        "ephemeris_loaded": "Available" if eph_ok else "Unavailable or not found at configured paths",
        "services": services,
        "is_demo": False,
    }


@app.get("/api/v1/system/capabilities")
def system_capabilities() -> dict:
    assist_ok, assist_detail, _ = _assist_environment()
    try:
        import rebound
        rebound_ok = True
        rebound_detail = f"REBOUND {getattr(rebound, '__version__', 'installed')} available; IAS15 is the validated Solar Radar integrator."
    except Exception as exc:
        rebound_ok = False
        rebound_detail = str(exc)

    physics = [
        {"id": "newtonian", "label": "Newtonian", "description": "Newtonian gravitational forces."},
        {"id": "gr_full", "label": "Newtonian + GR", "description": "The configured relativistic force model supported by this engine."},
    ]
    perturbers = [{"id": name, "label": name, "default_enabled": True} for name in DEFAULT_PERTURBERS]
    return {
        "supported_engines": [engine for engine, ok in (("assist", assist_ok), ("rebound", rebound_ok)) if ok],
        "default_coordinate_frame": FRAME,
        "default_origin": "Solar System barycentre; visual scene translated to the Sun-relative frame",
        "default_time_scale": "TDB",
        "assist": {
            "available": assist_ok,
            "unavailable_reason": None if assist_ok else assist_detail,
            "ephemeris_source": "JPL ASSIST ephemerides",
            "supported_physics_modes": physics,
            "max_horizon_days": MAX_HORIZON_DAYS,
            "min_step_days": 0.01,
            "max_step_days": 30.0,
            "note": "ASSIST uses its JPL ephemeris force model. The REBOUND perturber selection does not configure ASSIST force sources.",
        },
        "rebound": {
            "available": rebound_ok,
            "unavailable_reason": None if rebound_ok else rebound_detail,
            "supported_integrators": [{"id": "ias15", "label": "IAS15", "description": "Adaptive high-accuracy integrator; currently validated by Solar Radar."}],
            "supported_physics_modes": physics,
            "available_perturbers": perturbers,
            "max_horizon_days": MAX_HORIZON_DAYS,
            "min_step_days": 0.01,
            "max_step_days": 30.0,
            "note": "REBOUND integrates the selected massive bodies. The Sun is required.",
        },
        "supports_covariance_uncertainty": False,
        "supports_backtesting": True,
        "is_demo": False,
    }


@app.get("/api/v1/scene/ephemeris")
def scene_ephemeris(epoch_utc: datetime | None = Query(default=None)) -> dict:
    epoch_utc = epoch_utc or datetime.now(timezone.utc)
    epoch = _jd_tdb(epoch_utc)
    result = horizons.get_perturber_states(tuple(DEFAULT_PERTURBERS), epoch)
    if not result.ok:
        raise HTTPException(status_code=502, detail=f"JPL Horizons planetary state retrieval failed: {result.message}")

    states = {item.designation.strip().casefold(): item for item in result.data}
    sun = states.get("sun")
    if sun is None:
        raise HTTPException(status_code=502, detail="JPL Horizons response did not contain the Sun state.")
    sun_pos = np.asarray(sun.position_au, dtype=float)
    positions = {"Sun": {"x": 0.0, "y": 0.0, "z": 0.0}}
    for item in result.data:
        name = item.designation.strip()
        if name.casefold() == "sun":
            continue
        positions[name] = _xyz(np.asarray(item.position_au, dtype=float) - sun_pos)
    return {
        "epoch_utc": _utc_aware(epoch_utc).isoformat().replace("+00:00", "Z"),
        "epoch_jd_tdb": epoch,
        "coordinate_frame": f"{FRAME}; translated to Sun-relative positions for display",
        "origin": "Sun-relative display coordinates derived from JPL Horizons barycentric states",
        "positions_au": positions,
        "source": "JPL Horizons",
        "warnings": ["Planet positions are current-epoch JPL Horizons states. Dashed orbit guides are visual reference guides, not integrated trajectories."],
        "is_demo": False,
    }


@app.get("/api/v1/objects/resolve")
def resolve_object(designation: str = Query(min_length=1, max_length=128), epoch_utc: datetime | None = Query(default=None)) -> dict:
    epoch_utc = epoch_utc or datetime.now(timezone.utc)
    clean = designation.strip()
    epoch = _jd_tdb(epoch_utc)
    state_result = horizons.get_state_vector(clean, epoch)
    if not state_result.ok:
        raise HTTPException(status_code=422, detail=f"JPL Horizons could not resolve {clean!r}: {state_result.message}")

    covariance_result = sbdb.get_orbital_covariance(clean)
    covariance_available = covariance_result.ok
    warnings = []
    covariance_source = "JPL SBDB" if covariance_available else None
    if not covariance_available:
        warnings.append("No usable SBDB covariance was retrieved. This does not prevent numerical prediction.")
    return {
        "designation": state_result.data.designation,
        "full_name": state_result.data.designation,
        "spkid": None,
        "object_kind": "unknown",
        "source": state_result.data.source,
        "resolved_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "orbital_elements": None,
        "physical_properties": None,
        "covariance_available": covariance_available,
        "covariance_source": covariance_source,
        "state_vector": {
            "epoch_jd_tdb": state_result.data.epoch_jd_tdb,
            "position_au": _xyz(state_result.data.position_au),
            "velocity_au_per_day": _xyz(state_result.data.velocity_au_per_day),
            "coordinate_frame": state_result.data.frame,
        },
        "warnings": warnings,
        "is_demo": False,
    }


@app.get("/api/v1/predictions")
def list_predictions() -> list[dict]:
    _cleanup_result_storage()
    with _result_lock:
        retained = list(reversed(_predictions.values()))
    return [json.loads(item["payload_json"]) for item in retained]


@app.post("/api/v1/predictions")
def create_prediction(request: PredictionRequest) -> dict:
    designation = request.designation.strip()
    if not designation:
        raise HTTPException(status_code=422, detail="Enter a target designation.")
    if request.integrator != "ias15":
        raise HTTPException(status_code=422, detail="IAS15 is the currently validated and implemented Solar Radar integrator.")
    if request.output_step_days < 0.01:
        raise HTTPException(status_code=422, detail="Output interval cannot be smaller than 0.01 days.")
    sample_count = int(math.floor(request.horizon_days / request.output_step_days + 1e-12)) + 2
    if sample_count > MAX_OUTPUT_SAMPLES:
        raise HTTPException(status_code=422, detail=f"Requested prediction could exceed {MAX_OUTPUT_SAMPLES:,} output samples. Increase the output interval or shorten the forecast.")

    chosen_perturbers = tuple(request.perturbers or DEFAULT_PERTURBERS)
    if request.engine == "rebound" and "Sun" not in chosen_perturbers:
        raise HTTPException(status_code=422, detail="The Sun must remain selected as a REBOUND gravitational perturber.")
    if request.engine == "assist":
        chosen_perturbers = tuple(DEFAULT_PERTURBERS)

    nongrav_parameters, _, nongrav_provenance = _nongrav_for_request(
        designation,
        request.engine,
        request.non_gravitational_parameters,
    )

    try:
        config = SimulationConfig(
            integrator=request.integrator,
            horizon_days=float(request.horizon_days),
            output_step_days=float(request.output_step_days),
            perturbers=chosen_perturbers,
            physics_model=request.physics_mode,
            engine=request.engine,
            non_gravitational_parameters=nongrav_parameters,
            non_gravitational_provenance=nongrav_provenance,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not _expensive_request_slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Too many expensive simulations are running. Retry shortly.")
    try:
        result = prediction.predict(designation, _jd_tdb(request.epoch_utc), config)
        if not result.ok:
            raise HTTPException(status_code=502, detail=f"Prediction failed in {result.source}.")
        return _build_prediction_payload(designation, request.engine, config, result.data, request.epoch_utc)
    finally:
        _expensive_request_slots.release()


@app.get("/api/v1/predictions/{prediction_id}")
def get_prediction(prediction_id: str) -> dict:
    item = _retained_result(_predictions, prediction_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Prediction was not found in this API session.")
    return json.loads(item["payload_json"])


@app.get("/api/v1/predictions/{prediction_id}/encounters")
def get_prediction_encounters(prediction_id: str, threshold_au: float = Query(default=0.05, gt=0, le=5.0)) -> dict:
    item = _retained_result(_predictions, prediction_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Prediction was not found in this API session.")
    payload = json.loads(item["payload_json"])
    output = item["output"]
    if not output.target_trajectories:
        raise HTTPException(status_code=502, detail="Prediction has no target trajectory.")
    others = [p for p in (output.perturber_trajectories or []) if p.designation.casefold() != "sun"]
    local = encounters.find_close_approaches(output.target_trajectories[0], others, threshold_au=threshold_au)
    local_rows = []
    if local.ok:
        for index, value in enumerate(local.data):
            local_rows.append({
                "encounter_id": f"local-{prediction_id}-{index}",
                "body": value.body,
                "epoch_utc": _jd_to_utc(value.time_jd_tdb),
                "jd_tdb": float(value.time_jd_tdb),
                "min_distance_au": float(value.distance_au),
                "min_distance_km": float(value.distance_au * AU_KM),
                "relative_velocity_km_s": float(value.relative_speed_km_s),
                "source_kind": "local_simulation",
                "source_label": "Solar Radar simulated trajectory",
                "calculation_context": "Calculated from the actual integrated target and planetary trajectory samples.",
            })

    target = output.target_trajectories[0]
    start_jd = float(target.times_jd_tdb[0])
    end_jd = float(target.times_jd_tdb[-1])
    cad = fetch_close_approach_reference(payload["designation"], start_jd, end_jd, dist_max_au=threshold_au)
    cad_rows = []
    cad_available = cad.status.value in {"ok", "empty"}
    if cad.ok:
        for index, value in enumerate(cad.data):
            cad_rows.append({
                "encounter_id": f"cad-{prediction_id}-{index}",
                "body": value.body,
                "epoch_utc": _jd_to_utc(value.time_jd_tdb),
                "jd_tdb": float(value.time_jd_tdb),
                "min_distance_au": float(value.distance_au),
                "min_distance_km": float(value.distance_au * AU_KM),
                "relative_velocity_km_s": float(value.relative_speed_km_s),
                "source_kind": "jpl_cad_reference",
                "source_label": "JPL Close Approach Data reference",
                "calculation_context": "External catalogue reference from the JPL CAD orbit solution; not calculated from this simulation.",
            })
    return {
        "prediction_id": prediction_id,
        "designation": payload["designation"],
        "engine": payload["engine"],
        "local_encounters": local_rows,
        "jpl_cad_reference_encounters": cad_rows,
        "cad_available": cad_available,
        "cad_note": cad.message,
        "warnings": ([] if cad_available else [cad.message]),
        "is_demo": False,
    }


@app.get("/api/v1/predictions/{prediction_id}/uncertainty")
def get_prediction_uncertainty(prediction_id: str) -> dict:
    item = _retained_result(_predictions, prediction_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Prediction was not found in this API session.")
    payload = json.loads(item["payload_json"])
    designation = payload["designation"]
    covariance = sbdb.get_orbital_covariance(designation)
    source = "JPL SBDB" if covariance.ok else None
    epoch = _jd_to_utc(covariance.data.epoch_jd_tdb) if covariance.ok else None
    reason = "SBDB covariance exists, but general covariance propagation into position-space prediction uncertainty is not currently coupled to live predictions." if covariance.ok else f"No usable SBDB covariance was retrieved: {covariance.message}"
    return {
        "prediction_id": prediction_id,
        "designation": designation,
        "available": False,
        "unavailable_reason": reason,
        "covariance_source": source,
        "covariance_epoch_utc": epoch,
        "coordinate_frame": payload["coordinate_frame"],
        "principal_axes": [],
        "propagation_series": [],
        "monte_carlo": None,
        "warnings": [reason],
        "is_demo": False,
    }


@app.get("/api/v1/backtests")
def list_backtests() -> list[dict]:
    _cleanup_result_storage()
    with _result_lock:
        retained = list(reversed(_backtests.values()))
    return [json.loads(item["payload_json"]) for item in retained]


@app.post("/api/v1/backtests")
def create_backtest(request: BacktestRequest) -> dict:
    designation = request.designation.strip()
    if request.integrator != "ias15":
        raise HTTPException(status_code=422, detail="IAS15 is the currently validated and implemented Solar Radar integrator.")
    horizon = float(request.horizon_days)
    checkpoint_step = float(request.checkpoint_step_days)
    estimated_checkpoints = math.ceil(horizon / checkpoint_step) + 1
    if estimated_checkpoints > MAX_BACKTEST_CHECKPOINTS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Backtests are limited to {MAX_BACKTEST_CHECKPOINTS} JPL comparison "
                "checkpoints. Increase the checkpoint interval or shorten the forecast."
            ),
        )

    checkpoints = [0.0]
    day = checkpoint_step
    while day < horizon - 1e-9:
        checkpoints.append(day)
        day += checkpoint_step
    if not math.isclose(checkpoints[-1], horizon, rel_tol=0.0, abs_tol=1e-9):
        checkpoints.append(horizon)
    if len(checkpoints) > MAX_BACKTEST_CHECKPOINTS:
        raise HTTPException(
            status_code=422,
            detail=f"Backtests are limited to {MAX_BACKTEST_CHECKPOINTS} JPL comparison checkpoints.",
        )

    perturbers = tuple(request.perturbers or DEFAULT_PERTURBERS)
    if request.engine == "rebound" and "Sun" not in perturbers:
        raise HTTPException(status_code=422, detail="The Sun must remain selected as a REBOUND perturber.")
    if request.engine == "assist":
        perturbers = tuple(DEFAULT_PERTURBERS)
    output_step = max(0.01, min(0.25, float(request.checkpoint_step_days) / 4.0))
    nongrav_parameters, nongrav_metadata, nongrav_provenance = _nongrav_for_request(
        designation,
        request.engine,
        request.non_gravitational_parameters,
    )
    try:
        config = SimulationConfig(
            integrator=request.integrator,
            horizon_days=float(request.horizon_days),
            output_step_days=output_step,
            perturbers=perturbers,
            physics_model=request.physics_mode,
            engine=request.engine,
            non_gravitational_parameters=nongrav_parameters,
            non_gravitational_provenance=nongrav_provenance,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not _expensive_request_slots.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="Too many expensive simulations are running. Retry shortly.")
    try:
        result = backtesting.run_backtest(designation, _jd_tdb(request.start_epoch_utc), config, checkpoints)
        if not result.ok:
            raise HTTPException(status_code=502, detail="Backtest failed in the numerical pipeline.")
    finally:
        _expensive_request_slots.release()

    report = result.data
    position_errors = np.asarray([point.position_error_km for point in report.points], dtype=float)
    velocity_errors = np.asarray([point.velocity_error_km_s for point in report.points], dtype=float)
    rows = []
    for point in report.points:
        rows.append({
            "time_utc": _jd_to_utc(point.epoch_jd_tdb),
            "jd_tdb": float(point.epoch_jd_tdb),
            "elapsed_days": float(point.day_after_start),
            "position_residual_au": float(point.position_error_km / AU_KM),
            "position_residual_km": float(point.position_error_km),
            "velocity_residual_m_s": float(point.velocity_error_km_s * 1000.0),
            "predicted_position_au": _xyz(point.predicted_position_au),
            "reference_position_au": _xyz(point.reference_position_au),
        })
    backtest_id = str(uuid.uuid4())
    payload = {
        "backtest_id": backtest_id,
        "designation": designation,
        "engine": request.engine,
        "status": "completed",
        "start_epoch_utc": _utc_aware(request.start_epoch_utc).isoformat().replace("+00:00", "Z"),
        "horizon_days": float(request.horizon_days),
        "configuration": {
            "integrator": config.integrator,
            "physics_mode": config.physics_model,
            "perturbers": list(config.perturbers) if request.engine == "rebound" else None,
            "horizon_days": float(request.horizon_days),
            "checkpoint_step_days": float(request.checkpoint_step_days),
            "start_epoch_utc": _utc_aware(request.start_epoch_utc).isoformat().replace("+00:00", "Z"),
            "non_gravitational_parameters": {
                "A1": config.non_gravitational_parameters[0],
                "A2": config.non_gravitational_parameters[1],
                "A3": config.non_gravitational_parameters[2],
                "units": "AU/day^2",
                "provenance": (
                    asdict(config.non_gravitational_provenance)
                    if config.non_gravitational_provenance is not None
                    else nongrav_metadata
                ),
            },
        },
        "coordinate_frame": FRAME,
        "origin": "Solar System barycentre",
        "reference_source": "JPL Horizons ephemeris states",
        "residual_classification": "Model-to-reference ephemeris residual; not independent blind optical-astrometry validation.",
        "summary": {
            "checkpoint_count": int(len(rows)),
            "rms_position_residual_km": float(np.sqrt(np.mean(position_errors ** 2))) if len(position_errors) else 0.0,
            "max_position_residual_km": float(np.max(position_errors)) if len(position_errors) else 0.0,
            "final_position_residual_km": float(position_errors[-1]) if len(position_errors) else 0.0,
            "rms_velocity_residual_m_s": float(np.sqrt(np.mean((velocity_errors * 1000.0) ** 2))) if len(velocity_errors) else None,
            "max_velocity_residual_m_s": float(np.max(velocity_errors * 1000.0)) if len(velocity_errors) else None,
        },
        "checkpoints": rows,
        "warnings": ["These are comparisons against JPL Horizons ephemeris states, not independent observations or proof of real-world forecast accuracy."],
        "is_demo": False,
    }
    _store_result(_backtests, backtest_id, payload)
    return payload


@app.get("/api/v1/backtests/{backtest_id}")
def get_backtest(backtest_id: str) -> dict:
    item = _retained_result(_backtests, backtest_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Backtest was not found in this API session.")
    return json.loads(item["payload_json"])
