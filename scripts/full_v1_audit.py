#!/usr/bin/env python3
"""
Solar Radar V1 full capability + source audit.

Read-only with respect to the repository: this script does not edit project
files, install packages, change Git state, or create a commit. It writes the
audit bundle under the user's home directory (outside the repository).

Default run:
    python scripts/full_v1_audit.py

Optional:
    python scripts/full_v1_audit.py --target "2024 YR4" --horizon-days 30
    python scripts/full_v1_audit.py --skip-live
    python scripts/full_v1_audit.py --skip-tests
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import os
import pkgutil
import re
import shutil
import subprocess
import sys
import textwrap
import time
import traceback
import urllib.request
import zipfile
from datetime import datetime, timezone, time as datetime_time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = Path(__file__).resolve()
HOME = Path.home()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__", ".pytest_cache",
    ".mypy_cache", ".ruff_cache", ".cache", "node_modules", "dist", "build",
    ".tox", "htmlcov", ".coverage_cache", ".idea", ".vscode",
}
EXCLUDED_NAMES = {
    ".env", ".env.local", ".env.production", ".env.development",
    "secrets.toml", "credentials.json", "service-account.json",
}
SENSITIVE_SUFFIXES = {".pem", ".key", ".p12", ".pfx", ".sqlite", ".sqlite3", ".db"}
TEXT_SUFFIXES = {
    ".py", ".md", ".rst", ".txt", ".toml", ".ini", ".cfg", ".yaml", ".yml",
    ".json", ".jsonl", ".ipynb", ".csv", ".tsv", ".sql", ".html", ".css", ".js", ".mjs",
    ".cjs", ".ts", ".tsx", ".jsx", ".sh", ".ps1", ".bat", ".xml", ".svg",
    ".gitignore", ".dockerignore", ".lock",
}
ASSET_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".ico"}
ALWAYS_INCLUDE_NAMES = {
    "Dockerfile", "Makefile", "Procfile", "requirements.txt", "pyproject.toml",
    "setup.cfg", "setup.py", "Pipfile", "Pipfile.lock", "poetry.lock",
    "uv.lock", "LICENSE", "LICENSE.md", ".gitignore", ".dockerignore",
}
MAX_TEXT_BYTES = 5 * 1024 * 1024
MAX_ASSET_BYTES = 5 * 1024 * 1024

SECRET_PATTERNS = [
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9]{24,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----.*?-----END (?:RSA |EC |OPENSSH )?PRIVATE KEY-----", re.S),
]

def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_utc")

def jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(v) for v in value]
    if hasattr(value, "value") and isinstance(getattr(value, "value"), (str, int, float)):
        return value.value
    if hasattr(value, "__dict__"):
        return {k: jsonable(v) for k, v in vars(value).items() if not k.startswith("_")}
    return str(value)

def run_command(command: list[str], cwd: Path, timeout: int = 1200) -> dict[str, Any]:
    started = time.monotonic()
    try:
        proc = subprocess.run(
            command, cwd=str(cwd), text=True, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, timeout=timeout, check=False,
        )
        return {
            "command": command,
            "returncode": proc.returncode,
            "duration_seconds": round(time.monotonic() - started, 3),
            "output": proc.stdout,
            "timed_out": False,
        }
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", "replace")
        return {
            "command": command,
            "returncode": 124,
            "duration_seconds": round(time.monotonic() - started, 3),
            "output": str(output) + f"\nTIMED OUT after {timeout} seconds.",
            "timed_out": True,
        }
    except Exception:
        return {
            "command": command,
            "returncode": 125,
            "duration_seconds": round(time.monotonic() - started, 3),
            "output": traceback.format_exc(),
            "timed_out": False,
        }

def git_output(*args: str) -> str:
    result = run_command(["git", *args], ROOT, timeout=30)
    return result["output"].strip()

def walk_project_files() -> list[Path]:
    result: list[Path] = []
    for current, dirs, files in os.walk(ROOT):
        dirs[:] = sorted(
            d for d in dirs
            if d not in EXCLUDED_DIRS and not d.startswith(".venv")
        )
        base = Path(current)
        for filename in sorted(files):
            path = base / filename
            if path == SCRIPT_PATH:
                # Include this audit script in the bundle as a normal source file.
                pass
            result.append(path)
    return sorted(result, key=lambda p: p.relative_to(ROOT).as_posix().lower())

def exclusion_reason(path: Path) -> str | None:
    name = path.name
    lower = name.lower()
    suffix = path.suffix.lower()

    if lower in EXCLUDED_NAMES or lower.startswith(".env"):
        return "sensitive configuration / credentials file"
    if suffix in SENSITIVE_SUFFIXES or any(x in lower for x in ("credential", "service-account", "private-key")):
        return "sensitive key / database file"
    if suffix in {".zip", ".gz", ".bz2", ".xz", ".whl", ".egg", ".pyc", ".pyo", ".log"}:
        return "generated archive, log, bytecode or package"
    if lower in {"known_hosts", "id_rsa", "id_ed25519"}:
        return "SSH credential file"

    try:
        size = path.stat().st_size
    except OSError:
        return "could not stat file"

    if suffix in TEXT_SUFFIXES or name in ALWAYS_INCLUDE_NAMES or name.startswith("requirements"):
        if size > MAX_TEXT_BYTES:
            return f"text file exceeds {MAX_TEXT_BYTES} byte safety limit"
        return None
    if suffix in ASSET_SUFFIXES:
        if size > MAX_ASSET_BYTES:
            return f"asset exceeds {MAX_ASSET_BYTES} byte safety limit"
        return None
    return "non-source / unsupported file type (listed in inventory only)"

def safe_copy(path: Path, destination: Path) -> tuple[bool, str]:
    reason = exclusion_reason(path)
    if reason:
        return False, reason

    relative = path.relative_to(ROOT)
    target = destination / "SOURCE" / relative
    target.parent.mkdir(parents=True, exist_ok=True)

    try:
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in ALWAYS_INCLUDE_NAMES or path.name.startswith("requirements"):
            raw = path.read_bytes()
            content = raw.decode("utf-8", "replace")
            redactions = 0
            for pattern in SECRET_PATTERNS:
                content, count = pattern.subn("[REDACTED_SECRET]", content)
                redactions += count
            target.write_text(content, encoding="utf-8")
            if redactions:
                return True, f"included; redacted {redactions} secret-like token(s)"
        else:
            shutil.copy2(path, target)
        return True, "included"
    except Exception as exc:
        return False, f"copy failed: {type(exc).__name__}: {exc}"

def make_inventory(files: list[Path], destination: Path) -> tuple[list[dict[str, Any]], list[Path]]:
    rows: list[dict[str, Any]] = []
    included: list[Path] = []
    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            size = -1
        copied, reason = safe_copy(path, destination)
        if copied:
            included.append(path)
        rows.append({
            "path": relative,
            "bytes": size,
            "suffix": path.suffix.lower(),
            "included_in_source_bundle": copied,
            "reason": reason,
        })
    csv_path = destination / "FILE_INVENTORY.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [
            "path", "bytes", "suffix", "included_in_source_bundle", "reason"
        ])
        writer.writeheader()
        writer.writerows(rows)
    return rows, included

def build_tree(rows: list[dict[str, Any]]) -> str:
    tree: dict[str, Any] = {}
    for row in rows:
        parts = row["path"].split("/")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = {
            "__file__": True,
            "bytes": row["bytes"],
            "included": row["included_in_source_bundle"],
            "reason": row["reason"],
        }

    lines = [ROOT.name + "/"]
    def render(node: dict[str, Any], prefix: str = "") -> None:
        entries = sorted(node.items(), key=lambda item: ("__file__" in item[1], item[0].lower()))
        for index, (name, value) in enumerate(entries):
            last = index == len(entries) - 1
            branch = "└── " if last else "├── "
            if value.get("__file__"):
                flag = "included" if value["included"] else "excluded"
                lines.append(
                    f"{prefix}{branch}{name}  [{value['bytes']} bytes; {flag}: {value['reason']}]"
                )
            else:
                lines.append(f"{prefix}{branch}{name}/")
                render(value, prefix + ("    " if last else "│   "))
    render(tree)
    return "\n".join(lines) + "\n"

def scan_python(root: Path) -> dict[str, Any]:
    files = sorted(
        p for p in walk_project_files()
        if p.suffix.lower() == ".py"
    )
    compiled, failures, imports = [], [], {}
    for path in files:
        rel = path.relative_to(root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel)
            compile(tree, rel, "exec")
            compiled.append(rel)
            imports[rel] = sorted({
                node.module or ""
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom)
            } | {
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            })
        except Exception as exc:
            failures.append({
                "file": rel,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return {
        "python_files_found": len(files),
        "compiled": compiled,
        "compile_failures": failures,
        "imports": imports,
    }

def import_project_modules() -> dict[str, Any]:
    results = []
    try:
        package = importlib.import_module("solar_radar")
        for item in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
            started = time.monotonic()
            try:
                importlib.import_module(item.name)
                results.append({
                    "module": item.name, "status": "ok",
                    "duration_seconds": round(time.monotonic() - started, 3),
                })
            except Exception as exc:
                results.append({
                    "module": item.name, "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                })
    except Exception as exc:
        results.append({
            "module": "solar_radar", "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
    return {
        "modules_found": len(results),
        "passed": sum(x["status"] == "ok" for x in results),
        "failed": sum(x["status"] != "ok" for x in results),
        "results": results,
    }

def package_inventory() -> dict[str, Any]:
    wanted = [
        "streamlit", "rebound", "reboundx", "assist", "numpy", "scipy",
        "pandas", "plotly", "astropy", "requests", "pytest", "coverage",
    ]
    versions = {}
    for name in wanted:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    freeze = run_command([sys.executable, "-m", "pip", "freeze"], ROOT, timeout=120)
    pip_check = run_command([sys.executable, "-m", "pip", "check"], ROOT, timeout=120)
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": sys.platform,
        "versions": versions,
        "pip_freeze": freeze["output"],
        "pip_check": pip_check,
    }

def app_health() -> dict[str, Any]:
    url = os.environ.get("SOLAR_RADAR_HEALTH_URL", "http://127.0.0.1:8501/_stcore/health")
    started = time.monotonic()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "Solar-Radar-V1-Audit/1.0"})
        with urllib.request.urlopen(request, timeout=5) as response:
            body = response.read(2048).decode("utf-8", "replace")
            return {
                "url": url, "status_code": response.status, "body": body,
                "ok": response.status == 200 and body.strip().lower() == "ok",
                "duration_seconds": round(time.monotonic() - started, 3),
            }
    except Exception as exc:
        return {
            "url": url, "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
            "duration_seconds": round(time.monotonic() - started, 3),
        }

def live_audit(target: str, horizon_days: float, output_step_days: float) -> dict[str, Any]:
    result: dict[str, Any] = {
        "enabled": True,
        "target": target,
        "horizon_days": horizon_days,
        "output_step_days": output_step_days,
        "engines": {},
        "horizons_references": {},
        "encounters": {},
        "nasa_cad": {},
        "sbdb": {},
        "backtest": {},
        "notes": [
            "Residuals against Horizons are model-to-model consistency checks.",
            "They are not blind validation against withheld observations.",
        ],
    }

    try:
        import numpy as np
        from astropy.time import Time
        from solar_radar import prediction, horizons, backtesting, encounters
        from solar_radar.models import SimulationConfig
        from solar_radar.sources import nasa
        from solar_radar import sbdb

        start = datetime.now(timezone.utc).date()
        epoch_dt = datetime.combine(start, datetime_time.min, tzinfo=timezone.utc)
        epoch = float(Time(epoch_dt, scale="utc").tdb.jd)
        result["start_date_utc"] = start.isoformat()
        result["start_epoch_jd_tdb"] = epoch

        sample_days = sorted(set(
            d for d in (0.0, 1.0, 7.0, 15.0, horizon_days)
            if 0.0 <= d <= horizon_days
        ))
        references = {}
        reference_vectors = {}
        for day in sample_days:
            ref = horizons.get_state_vector(target, epoch + day)
            if ref.ok:
                reference_vectors[day] = ref.data
                references[str(day)] = {
                    "status": ref.status.value,
                    "designation": ref.data.designation,
                    "position_au": list(ref.data.position_au),
                    "velocity_au_per_day": list(ref.data.velocity_au_per_day),
                }
            else:
                references[str(day)] = {
                    "status": ref.status.value, "message": ref.message,
                }
        result["horizons_references"] = references

        successful_outputs = {}
        for engine in ("assist", "rebound"):
            config = SimulationConfig(
                engine=engine,
                physics_model="gr_full",
                horizon_days=float(horizon_days),
                output_step_days=float(output_step_days),
            )
            started = time.monotonic()
            try:
                prediction_result = prediction.predict(target, epoch, config)
                entry: dict[str, Any] = {
                    "status": prediction_result.status.value,
                    "source": prediction_result.source,
                    "message": prediction_result.message,
                    "duration_seconds": round(time.monotonic() - started, 3),
                }
                if prediction_result.ok:
                    output = prediction_result.data
                    matching = [
                        t for t in output.target_trajectories
                        if t.designation.casefold() == target.casefold()
                    ]
                    if len(matching) != 1:
                        entry["identity_check"] = False
                        entry["returned_designations"] = [
                            t.designation for t in output.target_trajectories
                        ]
                    else:
                        track = matching[0]
                        entry.update({
                            "identity_check": True,
                            "returned_designation": track.designation,
                            "sample_count": int(len(track.times_jd_tdb)),
                            "position_shape": list(track.positions_au.shape),
                            "all_positions_finite": bool(np.isfinite(track.positions_au).all()),
                            "all_velocities_finite": bool(np.isfinite(track.velocities_au_per_day).all()),
                            "first_position_au": track.positions_au[0].tolist(),
                            "last_position_au": track.positions_au[-1].tolist(),
                        })
                        residuals = []
                        for day in sample_days:
                            reference = reference_vectors.get(day)
                            if reference is None:
                                residuals.append({
                                    "day": day, "status": "reference_unavailable",
                                    "message": references.get(str(day), {}).get("message", "JPL reference unavailable"),
                                })
                                continue
                            idx = int(np.argmin(np.abs(track.times_jd_tdb - (epoch + day))))
                            time_error = abs(float(track.times_jd_tdb[idx]) - (epoch + day))
                            if time_error > 1e-7:
                                residuals.append({
                                    "day": day, "status": "no_exact_sample",
                                    "nearest_sample_time_error_days": time_error,
                                })
                                continue
                            pos_km = float(
                                np.linalg.norm(track.positions_au[idx] - reference.position_au)
                                * 149597870.700
                            )
                            vel_m_s = float(
                                np.linalg.norm(
                                    track.velocities_au_per_day[idx] - reference.velocity_au_per_day
                                ) * 149597870.700 / 86400.0 * 1000.0
                            )
                            residuals.append({
                                "day": day,
                                "position_difference_km": pos_km,
                                "velocity_difference_m_s": vel_m_s,
                            })
                        entry["horizons_residuals"] = residuals
                        successful_outputs[engine] = output
                result["engines"][engine] = entry
            except Exception as exc:
                result["engines"][engine] = {
                    "status": "exception",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "duration_seconds": round(time.monotonic() - started, 3),
                }

        if "assist" in successful_outputs:
            output = successful_outputs["assist"]
            try:
                target_tracks = output.target_trajectories
                other_tracks = list(output.perturber_trajectories)
                if target_tracks:
                    encounter_result = encounters.find_close_approaches(
                        target_tracks[0], other_tracks, threshold_au=0.05
                    )
                    result["encounters"] = {
                        "status": encounter_result.status.value,
                        "message": encounter_result.message,
                        "count": len(encounter_result.data or []),
                        "items": jsonable(encounter_result.data or []),
                    }
            except Exception as exc:
                result["encounters"] = {
                    "status": "exception", "error": f"{type(exc).__name__}: {exc}",
                }

        try:
            cad_result = nasa.fetch_close_approach_reference(
                target,
                epoch,
                epoch + horizon_days,
                dist_max_au=0.05,
            )
            result["nasa_cad"] = {
                "status": cad_result.status.value,
                "message": cad_result.message,
                "count": len(cad_result.data or []),
                "items": jsonable(cad_result.data or []),
            }
        except Exception as exc:
            result["nasa_cad"] = {
                "status": "exception", "error": f"{type(exc).__name__}: {exc}",
            }

        try:
            elements = nasa.fetch_sbdb_elements(target)
            result["sbdb"]["elements"] = {
                "status": elements.status.value,
                "message": elements.message,
                "data": jsonable(elements.data),
            }
        except Exception as exc:
            result["sbdb"]["elements"] = {
                "status": "exception", "error": f"{type(exc).__name__}: {exc}",
            }

        try:
            covariance = sbdb.get_orbital_covariance(target)
            result["sbdb"]["covariance"] = {
                "status": covariance.status.value,
                "message": covariance.message,
                "data": jsonable(covariance.data),
            }
        except Exception as exc:
            result["sbdb"]["covariance"] = {
                "status": "exception", "error": f"{type(exc).__name__}: {exc}",
            }

        try:
            rebound_config = SimulationConfig(
                engine="rebound", physics_model="gr_full",
                horizon_days=float(horizon_days),
                output_step_days=float(output_step_days),
            )
            checkpoints = sorted(set(
                d for d in (7.0, 15.0, horizon_days)
                if 0.0 < d <= horizon_days
            ))
            bt = backtesting.run_backtest(
                designation=target,
                start_epoch_jd_tdb=epoch,
                config=rebound_config,
                checkpoint_days=checkpoints,
            )
            report = bt.data
            result["backtest"] = {
                "status": bt.status.value,
                "message": bt.message,
                "designation": getattr(report, "designation", None),
                "point_count": len(getattr(report, "points", ()) or ()),
                "points": jsonable(getattr(report, "points", ()) or ()),
                "perturber_point_count": len(getattr(report, "perturber_points", ()) or ()),
                "ias15_epsilon": getattr(report, "ias15_epsilon", None),
            }
        except Exception as exc:
            result["backtest"] = {
                "status": "exception", "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }

    except Exception as exc:
        result["fatal_error"] = f"{type(exc).__name__}: {exc}"
        result["fatal_traceback"] = traceback.format_exc()

    return result

def module_api_catalogue() -> str:
    lines = []
    try:
        package = importlib.import_module("solar_radar")
        for item in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
            try:
                module = importlib.import_module(item.name)
            except Exception as exc:
                lines.append(f"## {item.name}\n\nImport failed: {type(exc).__name__}: {exc}\n")
                continue
            functions = [
                (name, value) for name, value in inspect.getmembers(module, inspect.isfunction)
                if not name.startswith("_") and value.__module__ == module.__name__
            ]
            classes = [
                (name, value) for name, value in inspect.getmembers(module, inspect.isclass)
                if not name.startswith("_") and value.__module__ == module.__name__
            ]
            if not functions and not classes:
                continue
            lines.append(f"## {item.name}\n")
            for name, value in classes:
                lines.append(f"- class `{name}`")
            for name, value in functions:
                try:
                    signature = inspect.signature(value)
                except (TypeError, ValueError):
                    signature = "(signature unavailable)"
                lines.append(f"- `{name}{signature}`")
            lines.append("")
    except Exception as exc:
        lines.append(f"Module catalogue failed: {type(exc).__name__}: {exc}")
    return "\n".join(lines) + "\n"

def make_markdown_report(
    stamp: str,
    inventory: list[dict[str, Any]],
    compile_result: dict[str, Any],
    imports_result: dict[str, Any],
    packages: dict[str, Any],
    pytest_result: dict[str, Any] | None,
    live_result: dict[str, Any] | None,
    health: dict[str, Any],
    git: dict[str, str],
) -> str:
    included = sum(1 for row in inventory if row["included_in_source_bundle"])
    excluded = len(inventory) - included
    pages_match = re.search(
        r"st\.tabs\(\[(.*?)\]\)", (ROOT / "app.py").read_text(encoding="utf-8"), re.S
    ) if (ROOT / "app.py").exists() else None
    pages = re.findall(r'"([^"]+)"', pages_match.group(1)) if pages_match else []
    lines = [
        "# Solar Radar V1 Full Audit",
        "",
        f"- Audit timestamp (UTC): `{stamp}`",
        f"- Repository: `{ROOT}`",
        f"- Python: `{sys.version.split()[0]}`",
        f"- Git HEAD: `{git.get('head', 'unknown')}`",
        f"- Git branch: `{git.get('branch', 'unknown')}`",
        "",
        "## Executive status",
        "",
        f"- Python files statically compiled: **{len(compile_result['compiled'])}/{compile_result['python_files_found']}**",
        f"- Python compile failures: **{len(compile_result['compile_failures'])}**",
        f"- Package modules imported successfully: **{imports_result['passed']}/{imports_result['modules_found']}**",
        f"- Project files inventoried: **{len(inventory)}**",
        f"- Readable source/config/docs/assets included: **{included}**",
        f"- Excluded but inventoried: **{excluded}**",
        f"- Streamlit local health: **{'OK' if health.get('ok') else 'NOT CONFIRMED'}**",
    ]
    if pytest_result is not None:
        lines.append(
            f"- Full pytest exit code: **{pytest_result['returncode']}** "
            f"({pytest_result['duration_seconds']} seconds)"
        )
    else:
        lines.append("- Full pytest: **skipped by command-line option**")
    if live_result is not None:
        engine_ok = [
            name for name, data in live_result.get("engines", {}).items()
            if data.get("status") == "ok" and data.get("identity_check") is True
        ]
        lines.append(f"- Live prediction engines with successful target identity check: **{', '.join(engine_ok) or 'none'}**")
    else:
        lines.append("- Live API / prediction checks: **skipped by command-line option**")

    lines += [
        "",
        "## Application pages detected in app.py",
        "",
        *(f"- {page}" for page in pages),
        "",
        "## Git state",
        "",
        "```text",
        git.get("status", ""),
        "```",
        "",
        "## Python compilation",
        "",
        f"Passed files: {len(compile_result['compiled'])}",
        f"Failed files: {len(compile_result['compile_failures'])}",
    ]
    if compile_result["compile_failures"]:
        lines += ["", "```json", json.dumps(compile_result["compile_failures"], indent=2), "```"]
    lines += [
        "",
        "## Module import audit",
        "",
        f"Passed: {imports_result['passed']}; failed: {imports_result['failed']}",
    ]
    for item in imports_result["results"]:
        lines.append(f"- `{item['module']}`: {item['status']}" + (f" — {item.get('error')}" if item.get("error") else ""))
    lines += [
        "",
        "## Test suite",
        "",
        "See `TEST_RESULTS.txt` for complete output.",
        "",
        "## Dependency consistency",
        "",
        "See `PIP_CHECK.txt` and `DEPENDENCIES.txt`.",
        "",
        "## Live prediction / astronomy checks",
        "",
        "See `LIVE_RESULTS.json` for raw evidence and residuals.",
        "",
        "Important: residuals against JPL Horizons are model-to-model consistency checks. "
        "They are not independent blind validation against withheld observations.",
        "",
        "## Source bundle contents",
        "",
        "`SOURCE/` contains all included readable project files at their original relative paths. "
        "`FILE_INVENTORY.csv` lists every discovered file, its size, whether it was copied, "
        "and the reason when excluded. Secrets, virtual environments, caches, logs, bytecode, "
        "archives, databases and oversized/non-source artifacts are not copied.",
        "",
        "## Environment",
        "",
        "See `ENVIRONMENT.json` for OS, Python executable, package versions, and pip check.",
        "",
    ]
    return "\n".join(lines)

def main() -> int:
    parser = argparse.ArgumentParser(description="Run Solar Radar V1 full audit and source export.")
    parser.add_argument("--target", default="2024 YR4")
    parser.add_argument("--horizon-days", type=float, default=30.0)
    parser.add_argument("--output-step-days", type=float, default=0.25)
    parser.add_argument("--skip-live", action="store_true")
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--test-timeout", type=int, default=1200)
    args = parser.parse_args()

    if not (ROOT / "app.py").is_file() or not (ROOT / "solar_radar").is_dir():
        print(f"ERROR: run this script from its installed location inside the Solar Radar repo. Root resolved to {ROOT}", file=sys.stderr)
        return 2
    if args.horizon_days <= 0 or args.output_step_days <= 0:
        parser.error("horizon and output step must be positive")

    stamp = utc_stamp()
    output_dir = HOME / f"solar-radar-v1-audit-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)

    print("=" * 72)
    print("SOLAR RADAR V1 FULL AUDIT")
    print("=" * 72)
    print(f"Repository: {ROOT}")
    print(f"Output:     {output_dir}")
    print(f"Target:     {args.target}")
    print(f"Forecast:   {args.horizon_days} days")
    print()

    git = {
        "head": git_output("rev-parse", "--short", "HEAD"),
        "branch": git_output("branch", "--show-current"),
        "last_commit": git_output("log", "-1", "--format=%h %s"),
        "status": git_output("status", "--short"),
        "recent_history": git_output("log", "-10", "--oneline"),
        "diff_stat": git_output("diff", "--stat"),
    }
    (output_dir / "GIT_STATE.txt").write_text(
        "\n".join(f"{key}:\n{value}\n" for key, value in git.items()),
        encoding="utf-8",
    )

    print("[1/8] Inventory and source export...")
    project_files = walk_project_files()
    inventory, included = make_inventory(project_files, output_dir)
    (output_dir / "PROJECT_TREE.txt").write_text(build_tree(inventory), encoding="utf-8")

    print("[2/8] Python AST parse + compile...")
    compile_result = scan_python(ROOT)
    (output_dir / "PYTHON_COMPILE.json").write_text(
        json.dumps(compile_result, indent=2), encoding="utf-8"
    )

    print("[3/8] Import every solar_radar package module...")
    imports_result = import_project_modules()
    (output_dir / "IMPORT_RESULTS.json").write_text(
        json.dumps(imports_result, indent=2), encoding="utf-8"
    )
    (output_dir / "MODULE_API_CATALOGUE.md").write_text(
        module_api_catalogue(), encoding="utf-8"
    )

    print("[4/8] Environment and dependency consistency...")
    packages = package_inventory()
    (output_dir / "ENVIRONMENT.json").write_text(
        json.dumps({
            "python": packages["python"],
            "executable": packages["executable"],
            "platform": packages["platform"],
            "versions": packages["versions"],
        }, indent=2), encoding="utf-8"
    )
    (output_dir / "DEPENDENCIES.txt").write_text(
        packages["pip_freeze"], encoding="utf-8"
    )
    (output_dir / "PIP_CHECK.txt").write_text(
        packages["pip_check"]["output"], encoding="utf-8"
    )

    print("[5/8] Full pytest suite...")
    pytest_result = None
    if not args.skip_tests:
        pytest_result = run_command(
            [sys.executable, "-m", "pytest", "-q"],
            ROOT, timeout=args.test_timeout,
        )
        (output_dir / "TEST_RESULTS.txt").write_text(
            f"Command: {pytest_result['command']}\n"
            f"Exit code: {pytest_result['returncode']}\n"
            f"Duration seconds: {pytest_result['duration_seconds']}\n"
            f"Timed out: {pytest_result['timed_out']}\n\n"
            f"{pytest_result['output']}",
            encoding="utf-8",
        )
    else:
        (output_dir / "TEST_RESULTS.txt").write_text("Skipped by --skip-tests.\n", encoding="utf-8")

    print("[6/8] Live Streamlit health...")
    health = app_health()
    (output_dir / "APP_HEALTH.json").write_text(json.dumps(health, indent=2), encoding="utf-8")

    print("[7/8] Live JPL, ASSIST, REBOUND, backtest, encounter, CAD and SBDB checks...")
    live_result = None
    if not args.skip_live:
        live_result = live_audit(args.target, args.horizon_days, args.output_step_days)
        (output_dir / "LIVE_RESULTS.json").write_text(
            json.dumps(live_result, indent=2, default=str), encoding="utf-8"
        )
    else:
        (output_dir / "LIVE_RESULTS.json").write_text(
            json.dumps({"enabled": False, "reason": "Skipped by --skip-live"}, indent=2),
            encoding="utf-8",
        )

    print("[8/8] Generate manifest, report and ZIP...")
    markdown = make_markdown_report(
        stamp, inventory, compile_result, imports_result, packages,
        pytest_result, live_result, health, git,
    )
    (output_dir / "AUDIT_REPORT.md").write_text(markdown, encoding="utf-8")

    manifest_lines = []
    for path in sorted(p for p in output_dir.rglob("*") if p.is_file()):
        if path.name == "MANIFEST.sha256":
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {path.relative_to(output_dir).as_posix()}")
    (output_dir / "MANIFEST.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    zip_path = HOME / f"solar-radar-v1-audit-{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for path in sorted(p for p in output_dir.rglob("*") if p.is_file()):
            archive.write(path, arcname=f"{output_dir.name}/{path.relative_to(output_dir).as_posix()}")

    errors = (
        len(compile_result["compile_failures"])
        + imports_result["failed"]
        + (1 if pytest_result and pytest_result["returncode"] != 0 else 0)
        + (1 if packages["pip_check"]["returncode"] != 0 else 0)
    )
    if live_result is not None:
        engine_entries = live_result.get("engines", {})
        if engine_entries:
            errors += sum(1 for entry in engine_entries.values() if entry.get("status") != "ok")
        if live_result.get("backtest") and live_result["backtest"].get("status") not in (None, "ok"):
            errors += 1
    print()
    print("=" * 72)
    print("AUDIT FINISHED")
    print("=" * 72)
    print(f"Project files inventoried: {len(inventory)}")
    print(f"Source/config/docs/assets copied: {len(included)}")
    print(f"Python files compiled: {len(compile_result['compiled'])}/{compile_result['python_files_found']}")
    print(f"Package imports: {imports_result['passed']}/{imports_result['modules_found']} passed")
    print(f"Pytest exit code: {pytest_result['returncode'] if pytest_result else 'skipped'}")
    print(f"Live engines: {', '.join(k for k,v in (live_result or {}).get('engines',{}).items() if v.get('status') == 'ok') or 'not confirmed'}")
    print(f"Streamlit health: {'OK' if health.get('ok') else 'not confirmed'}")
    print(f"Audit folder: {output_dir}")
    print(f"ZIP bundle:   {zip_path}")
    print(f"Technical review blockers: {errors}")
    print()
    print("Do not commit the generated audit ZIP or folder to Git.")
    # A completed audit is a successful command even when it discovers failures.
    # All individual failures are recorded in the bundle for review.
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
