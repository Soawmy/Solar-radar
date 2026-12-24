#!/usr/bin/env python3
"""Solar Radar V1 backend release gate.

Run from the Solar Radar repository root:
    python solar_radar_v1_finalize.py

The script performs staged, low-memory validation. It does not repair or
rewrite application code. Only if every mandatory check passes does it update
README.md / PROJECT_STATE.md, write a release-gate report, and commit those
three explicit documentation files. Untracked research files are untouched.
"""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
from queue import Empty, Queue
from threading import Thread
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

TARGET = "2024 YR4"
HORIZON_DAYS = 30.0
OUTPUT_STEP_DAYS = 0.25
CHECKPOINT_DAYS = (7.0, 15.0, 30.0)
# Broad failure-detection bounds only. These are NOT claims about real-world
# forecast accuracy or independent validation.
MAX_TARGET_POSITION_RESIDUAL_KM = 100.0
MAX_PERTURBER_POSITION_RESIDUAL_KM = 100.0
MAX_TARGET_VELOCITY_RESIDUAL_KM_S = 0.01
MAX_PERTURBER_VELOCITY_RESIDUAL_KM_S = 0.01


def say(message: str) -> None:
    print(message, flush=True)


def locate_root() -> Path:
    candidates = [Path.cwd(), Path(__file__).resolve().parent, *Path.cwd().parents]
    for candidate in candidates:
        if ((candidate / ".git").exists()
                and (candidate / "app.py").is_file()
                and (candidate / "solar_radar").is_dir()):
            return candidate.resolve()
    raise SystemExit(
        "ERROR: Put this script in the Solar Radar repository root and run it there."
    )


def run_command(
    label: str,
    command: list[str],
    root: Path,
    log_path: Path,
    timeout: int = 900,
) -> str:
    say(f"\n========== {label} ==========")
    say("$ " + " ".join(command))
    try:
        process = subprocess.Popen(
            command,
            cwd=root,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise RuntimeError(f"Could not start {label}: {exc}") from exc

    captured: list[str] = []
    start = time.monotonic()
    assert process.stdout is not None
    lines: Queue[str | None] = Queue()

    def read_output() -> None:
        try:
            for item in process.stdout:
                lines.put(item)
        finally:
            lines.put(None)

    reader = Thread(target=read_output, daemon=True)
    reader.start()
    finished = False
    try:
        while not finished:
            elapsed = time.monotonic() - start
            if elapsed > timeout:
                process.kill()
                process.wait()
                raise RuntimeError(f"{label} exceeded its {timeout}s timeout.")
            try:
                line = lines.get(timeout=min(0.5, max(0.05, timeout - elapsed)))
            except Empty:
                continue
            if line is None:
                finished = True
                break
            captured.append(line)
            say(line.rstrip("\n"))
            with log_path.open("a", encoding="utf-8") as log:
                log.write(line)
        return_code = process.wait(timeout=10)
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        raise

    output = "".join(captured)
    if return_code != 0:
        raise RuntimeError(
            f"{label} failed with exit code {return_code}. "
            f"Last output:\n{output[-5000:]}"
        )
    say(f"PASS: {label}")
    return output


def git(root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def check_git_preflight(root: Path) -> tuple[str, str]:
    branch = git(root, "branch", "--show-current").stdout.strip()
    head = git(root, "rev-parse", "HEAD").stdout.strip()
    status = git(root, "status", "--porcelain", "--untracked-files=all").stdout
    tracked_changes = [line for line in status.splitlines() if not line.startswith("??")]
    if tracked_changes:
        raise RuntimeError(
            "Tracked/staged changes already exist. The release gate will not overwrite them:\n"
            + "\n".join(tracked_changes)
        )
    for required in ("README.md", "PROJECT_STATE.md", "requirements.txt",
                     "requirements-assist.txt", "requirements-assist.lock.txt",
                     "ASSIST_ENVIRONMENT.md"):
        if not (root / required).is_file():
            raise RuntimeError(f"Required project file is missing: {required}")
    tracked_docs = git(
        root, "ls-files", "--error-unmatch", "README.md", "PROJECT_STATE.md", check=False
    )
    if tracked_docs.returncode != 0:
        raise RuntimeError("README.md or PROJECT_STATE.md is not tracked by Git.")
    return branch, head


def compile_sources(root: Path) -> int:
    say("\n========== PYTHON SOURCE PARSE ==========")
    excluded = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", "node_modules"}
    files = []
    for path in root.rglob("*.py"):
        try:
            relative = path.relative_to(root)
        except ValueError:
            continue
        if any(part in excluded for part in relative.parts):
            continue
        if path.is_file():
            files.append(path)
    errors = []
    for path in sorted(files):
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        except (OSError, UnicodeError, SyntaxError) as exc:
            errors.append(f"{path.relative_to(root)}: {exc}")
    if errors:
        raise RuntimeError("Python source parse failures:\n" + "\n".join(errors))
    say(f"PASS: parsed {len(files)} Python files without writing bytecode.")
    return len(files)


def check_assist_environment(root: Path, log_path: Path) -> dict[str, Any]:
    say("\n========== ASSIST ENVIRONMENT ==========")
    configured = os.environ.get("SOLAR_RADAR_ASSIST_PYTHON")
    default_python = Path.home() / ".venvs" / "solar-radar-assist" / "bin" / "python"
    assist_python = Path(configured).expanduser() if configured else default_python
    if not assist_python.is_file():
        raise RuntimeError(f"ASSIST interpreter not found: {assist_python}")

    lock_file = root / "requirements-assist.lock.txt"
    lock_text = lock_file.read_text(encoding="utf-8")
    if not lock_text.strip():
        raise RuntimeError("requirements-assist.lock.txt is empty.")

    probe = r'''
import importlib.metadata as md, json, sys
packages = {}
for name in ("assist", "rebound", "numpy"):
    try: packages[name] = md.version(name)
    except md.PackageNotFoundError: packages[name] = None
print(json.dumps({"python":sys.version.split()[0],"executable":sys.executable,"packages":packages}))
'''
    result = subprocess.run(
        [str(assist_python), "-c", probe],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("Could not inspect ASSIST interpreter: " + result.stderr[-3000:])
    try:
        info = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as exc:
        raise RuntimeError("ASSIST interpreter returned invalid package information.") from exc

    for package in ("assist", "rebound", "numpy"):
        version = info["packages"].get(package)
        if not version:
            raise RuntimeError(f"ASSIST environment is missing package: {package}")
        if not re.search(rf"(?im)^{re.escape(package)}=={re.escape(version)}\s*$", lock_text):
            raise RuntimeError(
                f"ASSIST lockfile does not capture installed {package}=={version}."
            )

    ephem_dir = Path(os.environ.get(
        "SOLAR_RADAR_ASSIST_EPHEMERIS_DIR",
        str(Path.home() / ".cache" / "solar-radar-assist" / "ephemeris"),
    )).expanduser()
    planet_file = Path(os.environ.get(
        "SOLAR_RADAR_ASSIST_PLANET_FILE", str(ephem_dir / "linux_p1550p2650.440")
    )).expanduser()
    asteroid_file = Path(os.environ.get(
        "SOLAR_RADAR_ASSIST_ASTEROID_FILE", str(ephem_dir / "sb441-n16.bsp")
    )).expanduser()
    missing = [str(path) for path in (planet_file, asteroid_file) if not path.is_file()]
    if missing:
        raise RuntimeError("Required ASSIST JPL ephemeris file(s) missing:\n  " + "\n  ".join(missing))

    run_command(
        "ASSIST dependency consistency",
        [str(assist_python), "-m", "pip", "check"],
        root,
        log_path,
        timeout=120,
    )
    info["planet_ephemeris"] = str(planet_file)
    info["asteroid_ephemeris"] = str(asteroid_file)
    info["planet_ephemeris_bytes"] = planet_file.stat().st_size
    info["asteroid_ephemeris_bytes"] = asteroid_file.stat().st_size
    say(f"ASSIST Python: {info['python']}")
    say(f"ASSIST: {info['packages']['assist']} | REBOUND: {info['packages']['rebound']}")
    say(f"Planet ephemeris: {planet_file.stat().st_size:,} bytes")
    say(f"Small-body ephemeris: {asteroid_file.stat().st_size:,} bytes")
    return info


def live_science_checks(root: Path, report_dir: Path) -> dict[str, Any]:
    say("\n========== LIVE JPL + NUMERICAL ENGINE CHECKS ==========")
    sys.path.insert(0, str(root))
    import numpy as np
    import requests
    from astropy.time import Time
    from solar_radar.backtesting import run_backtest
    from solar_radar.backtest_exports import export_csv, export_json
    from solar_radar.config import DEFAULT_PERTURBERS, FRAME
    from solar_radar.models import SimulationConfig
    from solar_radar.sources.nasa import fetch_close_approach_reference
    from solar_radar.sbdb import get_orbital_covariance

    # Print a short progress line for each live HTTP request without exposing
    # query payloads or credentials.
    original_get = requests.get
    request_counter = {"count": 0}

    def traced_get(url, *args, **kwargs):
        request_counter["count"] += 1
        say(f"JPL/network request {request_counter['count']}: {urlparse_host(url)}")
        return original_get(url, *args, **kwargs)

    requests.get = traced_get
    epoch = float(Time.now().tdb.jd)
    results: dict[str, Any] = {
        "target": TARGET,
        "start_epoch_jd_tdb": epoch,
        "horizon_days": HORIZON_DAYS,
        "output_step_days": OUTPUT_STEP_DAYS,
        "checkpoint_days": list(CHECKPOINT_DAYS),
        "reference_frame": FRAME,
        "engines": {},
        "network_requests": None,
        "optional_services": {},
        "residual_thresholds": {
            "target_position_km": MAX_TARGET_POSITION_RESIDUAL_KM,
            "perturber_position_km": MAX_PERTURBER_POSITION_RESIDUAL_KM,
            "target_velocity_km_s": MAX_TARGET_VELOCITY_RESIDUAL_KM_S,
            "perturber_velocity_km_s": MAX_PERTURBER_VELOCITY_RESIDUAL_KM_S,
        },
    }

    try:
        for engine in ("assist", "rebound"):
            say(f"\n--- {engine.upper()} 30-day JPL backtest ---")
            config = SimulationConfig(
                engine=engine,
                integrator="ias15",
                horizon_days=HORIZON_DAYS,
                output_step_days=OUTPUT_STEP_DAYS,
                perturbers=tuple(DEFAULT_PERTURBERS),
                physics_model="newtonian",
            )
            backtest = run_backtest(TARGET, epoch, config, CHECKPOINT_DAYS)
            if not backtest.ok:
                raise RuntimeError(f"{engine.upper()} backtest failed: {backtest.message}")
            data = backtest.data
            if len(data.points) != len(CHECKPOINT_DAYS):
                raise RuntimeError(
                    f"{engine.upper()} returned {len(data.points)} target comparisons; "
                    f"expected {len(CHECKPOINT_DAYS)}."
                )
            expected_perturber_points = len(DEFAULT_PERTURBERS) * len(CHECKPOINT_DAYS)
            if len(data.perturber_points) != expected_perturber_points:
                raise RuntimeError(
                    f"{engine.upper()} returned {len(data.perturber_points)} planetary comparisons; "
                    f"expected {expected_perturber_points}."
                )
            if tuple(point.day_after_start for point in data.points) != CHECKPOINT_DAYS:
                raise RuntimeError(f"{engine.upper()} target checkpoints are incomplete or out of order.")

            target_pos = float(data.maximum_position_error_km)
            target_vel = float(data.maximum_velocity_error_km_s)
            perturber_pos = float(data.maximum_perturber_position_error_km)
            perturber_vel = float(data.maximum_perturber_velocity_error_km_s)
            metrics = (target_pos, target_vel, perturber_pos, perturber_vel)
            if not all(np.isfinite(value) for value in metrics):
                raise RuntimeError(f"{engine.upper()} produced non-finite JPL residuals.")
            if target_pos > MAX_TARGET_POSITION_RESIDUAL_KM:
                raise RuntimeError(
                    f"{engine.upper()} target residual {target_pos:g} km exceeds "
                    f"the {MAX_TARGET_POSITION_RESIDUAL_KM:g} km gross-failure threshold."
                )
            if perturber_pos > MAX_PERTURBER_POSITION_RESIDUAL_KM:
                raise RuntimeError(
                    f"{engine.upper()} planetary residual {perturber_pos:g} km exceeds "
                    f"the {MAX_PERTURBER_POSITION_RESIDUAL_KM:g} km gross-failure threshold."
                )
            if target_vel > MAX_TARGET_VELOCITY_RESIDUAL_KM_S:
                raise RuntimeError(
                    f"{engine.upper()} target velocity residual {target_vel:g} km/s exceeds "
                    f"the {MAX_TARGET_VELOCITY_RESIDUAL_KM_S:g} km/s threshold."
                )
            if perturber_vel > MAX_PERTURBER_VELOCITY_RESIDUAL_KM_S:
                raise RuntimeError(
                    f"{engine.upper()} planetary velocity residual {perturber_vel:g} km/s exceeds "
                    f"the {MAX_PERTURBER_VELOCITY_RESIDUAL_KM_S:g} km/s threshold."
                )

            engine_result = {
                "status": "PASS",
                "message": backtest.message,
                "target_comparisons": len(data.points),
                "planetary_comparisons": len(data.perturber_points),
                "maximum_target_position_residual_km": target_pos,
                "maximum_target_velocity_residual_km_s": target_vel,
                "maximum_perturber_position_residual_km": perturber_pos,
                "maximum_perturber_velocity_residual_km_s": perturber_vel,
            }
            results["engines"][engine] = engine_result

            csv_path = report_dir / f"{engine}_2024_YR4_30d_backtest.csv"
            json_path = report_dir / f"{engine}_2024_YR4_30d_backtest.json"
            csv_result = export_csv(data, csv_path)
            json_result = export_json(data, json_path)
            if not csv_result.ok or not json_result.ok:
                raise RuntimeError(
                    f"{engine.upper()} export failed: "
                    f"CSV={csv_result.message}; JSON={json_result.message}"
                )
            if not csv_path.is_file() or not json_path.is_file() or csv_path.stat().st_size == 0 or json_path.stat().st_size == 0:
                raise RuntimeError(f"{engine.upper()} exports were empty or missing.")
            engine_result["csv_export_bytes"] = csv_path.stat().st_size
            engine_result["json_export_bytes"] = json_path.stat().st_size
            say(
                f"PASS {engine.upper()}: target max {target_pos:.6f} km; "
                f"planet max {perturber_pos:.6f} km; "
                f"{len(data.perturber_points)} planetary comparisons; exports written."
            )

        # Optional data-source checks are recorded, but a temporary outage or
        # an object lacking a covariance must not invalidate the core engine.
        say("\n--- Optional JPL CAD reference lookup ---")
        try:
            cad = fetch_close_approach_reference(
                TARGET, epoch, epoch + 365.25, dist_max_au=0.05
            )
            cad_state = getattr(cad.status, "value", str(cad.status))
            results["optional_services"]["jpl_cad"] = {
                "status": cad_state,
                "message": cad.message,
                "records": len(cad.data) if cad.data is not None else None,
            }
            say(f"JPL CAD: {cad_state} - {cad.message}")
        except Exception as exc:  # noqa: BLE001 - optional external service
            results["optional_services"]["jpl_cad"] = {"status": "WARNING", "message": str(exc)}
            say(f"WARNING: JPL CAD optional check unavailable: {exc}")

        say("\n--- Optional JPL SBDB covariance lookup ---")
        try:
            covariance = get_orbital_covariance(TARGET)
            cov_state = getattr(covariance.status, "value", str(covariance.status))
            dim = None
            if covariance.ok:
                dim = int(covariance.data.matrix.shape[0])
            results["optional_services"]["jpl_sbdb_covariance"] = {
                "status": cov_state,
                "message": covariance.message,
                "dimension": dim,
            }
            say(f"JPL SBDB covariance: {cov_state} - {covariance.message}")
        except Exception as exc:  # noqa: BLE001 - optional external service
            results["optional_services"]["jpl_sbdb_covariance"] = {"status": "WARNING", "message": str(exc)}
            say(f"WARNING: JPL SBDB optional check unavailable: {exc}")

    finally:
        requests.get = original_get

    results["network_requests"] = request_counter["count"]
    return results


def urlparse_host(url: Any) -> str:
    from urllib.parse import urlparse
    try:
        return urlparse(str(url)).netloc or "network"
    except Exception:
        return "network"


def streamlit_health_check(root: Path, log_path: Path) -> dict[str, Any]:
    say("\n========== STREAMLIT SERVER SMOKE TEST ==========")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    health_url = f"http://127.0.0.1:{port}/_stcore/health"
    with log_path.open("a", encoding="utf-8") as server_log:
        process = subprocess.Popen(
            [
                sys.executable, "-m", "streamlit", "run", "app.py",
                "--server.address=127.0.0.1",
                f"--server.port={port}",
                "--server.headless=true",
                "--browser.gatherUsageStats=false",
            ],
            cwd=root,
            stdout=server_log,
            stderr=subprocess.STDOUT,
            env={**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"},
        )
        try:
            deadline = time.monotonic() + 60
            last_error = None
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    break
                try:
                    with urllib.request.urlopen(health_url, timeout=2) as response:
                        body = response.read().decode("utf-8", "replace").strip().lower()
                        if response.status == 200 and body == "ok":
                            say(f"PASS: Streamlit health endpoint returned {body!r} on port {port}.")
                            return {"status": "PASS", "port": port, "health_url": health_url}
                except (urllib.error.URLError, TimeoutError, OSError) as exc:
                    last_error = str(exc)
                time.sleep(1)
            server_log.flush()
            tail = ""
            try:
                tail = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
            except OSError:
                pass
            raise RuntimeError(
                "Streamlit did not become healthy within 60 seconds. "
                f"Last HTTP error: {last_error}\nServer log tail:\n{tail}"
            )
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)


def update_release_docs(
    root: Path,
    release_date: str,
    summary: dict[str, Any],
    report_relative: str,
) -> tuple[str, str, str]:
    readme_path = root / "README.md"
    state_path = root / "PROJECT_STATE.md"
    old_readme = readme_path.read_text(encoding="utf-8")
    old_state = state_path.read_text(encoding="utf-8")

    status_line = re.compile(r"(?m)^> \*\*Current status:.*$")
    if len(status_line.findall(old_readme)) != 1:
        raise RuntimeError("README current-status line is missing or ambiguous; no docs changed.")
    new_status = (
        f"> **Current status: V1 scientific core release gate passed ({release_date}).** "
        "The V1 backend supports user-entered known objects resolved by JPL Horizons. "
        "Both numerical engines, live JPL backtests, automated tests, dependency checks, "
        "exports, and Streamlit startup passed. Final UI design and visual acceptance remain. "
        "This is not a new-object discovery feed or an operational warning system."
    )
    new_readme = status_line.sub(new_status, old_readme, count=1)

    state_status = re.compile(r"(?m)^\*\*Current status:\*\*.*$")
    if len(state_status.findall(old_state)) != 1:
        raise RuntimeError("PROJECT_STATE current-status line is missing or ambiguous; no docs changed.")
    new_state = state_status.sub(
        "**Current status:** V1 scientific core release gate passed; final UI design/visual acceptance remains.",
        old_state,
        count=1,
    )
    updated_line = re.compile(r"(?m)^\*\*Last updated:\*\*.*$")
    if len(updated_line.findall(new_state)) == 1:
        new_state = updated_line.sub(f"**Last updated:** {release_date}", new_state, count=1)

    engines = summary["science"]["engines"]
    gate_section = f'''\n\n## V1 scientific core release gate\n\n**Result:** PASS on {release_date}.\n\n- Automated test suite: {summary['pytest_summary']}\n- Main Python dependency check: PASS\n- ASSIST environment: Python {summary['assist_environment']['python']}, ASSIST {summary['assist_environment']['packages']['assist']}, REBOUND {summary['assist_environment']['packages']['rebound']}; dependency lock and local JPL ephemerides verified\n- Live target: `{TARGET}`, {HORIZON_DAYS:g}-day forecast, {OUTPUT_STEP_DAYS:g}-day output interval\n- ASSIST target/planetary comparisons: {engines['assist']['target_comparisons']} / {engines['assist']['planetary_comparisons']}; maximum position residuals {engines['assist']['maximum_target_position_residual_km']:.6g} km / {engines['assist']['maximum_perturber_position_residual_km']:.6g} km\n- REBOUND target/planetary comparisons: {engines['rebound']['target_comparisons']} / {engines['rebound']['planetary_comparisons']}; maximum position residuals {engines['rebound']['maximum_target_position_residual_km']:.6g} km / {engines['rebound']['maximum_perturber_position_residual_km']:.6g} km\n- CSV and JSON backtest exports: PASS for both engines\n- Streamlit server health endpoint: PASS\n- Full machine-readable and detailed report: `{report_relative}` (external run logs/exports are under the user's home directory)\n\nResidual thresholds in this gate are gross regression checks, not a claim of real-world forecast accuracy or independent blind validation.\n\n## V1 scope boundary\n\nV1 is a **known-object prediction and analysis application**: the user supplies a designation that JPL Horizons can resolve. The following remain outside this V1 release scope: MPC NEOCP/PCCP live discovery, MPC orbit fallback, JPL Scout integration, automatic general-purpose covariance propagation coupled to every prediction, and independent chronological blind validation. The app must not be presented as a discovery radar or an operational impact-warning system.\n'''
    if "## V1 scientific core release gate" in new_state:
        raise RuntimeError("PROJECT_STATE already contains a V1 release-gate section; refusing duplicate update.")
    new_state += gate_section
    return old_readme, new_readme, new_state


def main() -> int:
    root = locate_root()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    release_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    out_dir = Path.home() / f"solar-radar-v1-finalization-{stamp}"
    out_dir.mkdir(parents=True, exist_ok=False)
    log_path = out_dir / "release_gate.log"
    json_path = out_dir / "release_gate.json"

    say(f"Solar Radar V1 backend release gate: {root}")
    say(f"Logs and live exports: {out_dir}")
    branch, starting_head = check_git_preflight(root)
    say(f"Branch: {branch} | starting commit: {starting_head[:12]}")
    say("Existing untracked files will be left untouched.")

    summary: dict[str, Any] = {
        "result": "RUNNING",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repository": str(root),
        "branch": branch,
        "starting_commit": starting_head,
        "scope": "known-object prediction and analysis; no discovery-feed claim",
        "target": TARGET,
        "checks": {},
        "warnings": [],
    }
    backup: dict[str, str] = {}
    new_report_path: Path | None = None
    staged = False
    commit_created = False
    try:
        parsed_count = compile_sources(root)
        summary["checks"]["python_source_parse"] = {"status": "PASS", "files": parsed_count}

        pip_output = run_command(
            "MAIN ENVIRONMENT DEPENDENCY CONSISTENCY",
            [sys.executable, "-m", "pip", "check"],
            root,
            log_path,
            timeout=180,
        )
        summary["checks"]["main_pip_check"] = "PASS"

        pytest_output = run_command(
            "FULL AUTOMATED TEST SUITE",
            [sys.executable, "-m", "pytest", "-q"],
            root,
            log_path,
            timeout=900,
        )
        summary_line = "unknown"
        for line in reversed(pytest_output.splitlines()):
            if " passed" in line and (" in " in line or " warnings" in line):
                summary_line = line.strip()
                break
        if summary_line == "unknown":
            raise RuntimeError("Pytest exited successfully but its pass summary could not be found.")
        summary["pytest_summary"] = summary_line
        summary["checks"]["pytest"] = "PASS"

        assist_info = check_assist_environment(root, log_path)
        summary["assist_environment"] = assist_info
        summary["checks"]["assist_environment_and_ephemerides"] = "PASS"

        science = live_science_checks(root, out_dir)
        summary["science"] = science
        summary["checks"]["live_assist_and_rebound_backtests"] = "PASS"
        for service_name, service_result in science["optional_services"].items():
            if service_result.get("status") not in {"ok", "empty"}:
                summary["warnings"].append(
                    f"Optional {service_name} check: {service_result.get('message', service_result.get('status'))}"
                )

        health = streamlit_health_check(root, log_path)
        summary["streamlit_health"] = health
        summary["checks"]["streamlit_server"] = "PASS"

        # Confirm repository sources did not change as a side effect of tests.
        diff_check = git(root, "diff", "--check", check=False)
        if diff_check.returncode != 0:
            raise RuntimeError("git diff --check failed:\n" + diff_check.stdout + diff_check.stderr)
        summary["checks"]["git_diff_check"] = "PASS"

        # Prepare a unique report path. Existing reports are never overwritten.
        report_dir = root / "reports" / "releases"
        report_dir.mkdir(parents=True, exist_ok=True)
        report_name = f"solar_radar_v1_backend_release_gate_{stamp}.md"
        new_report_path = report_dir / report_name
        if new_report_path.exists():
            raise RuntimeError(f"Refusing to overwrite existing release report: {new_report_path}")
        report_relative = new_report_path.relative_to(root).as_posix()

        old_readme, new_readme, new_state = update_release_docs(
            root, release_date, summary, report_relative
        )
        backup["README.md"] = old_readme
        backup["PROJECT_STATE.md"] = (root / "PROJECT_STATE.md").read_text(encoding="utf-8")

        report_md = f'''# Solar Radar V1 Backend Release Gate\n\n**Result:** PASS  \n**Date (UTC):** {release_date}  \n**Branch:** `{branch}`  \n**Starting commit:** `{starting_head}`  \n**Target:** `{TARGET}`  \n**Forecast:** {HORIZON_DAYS:g} days at {OUTPUT_STEP_DAYS:g}-day output intervals  \n**Checkpoints:** {", ".join(str(day) for day in CHECKPOINT_DAYS)} days\n\n## Automated verification\n\n- Python files parsed: {parsed_count}\n- Main dependencies: PASS\n- ASSIST dependencies and ephemerides: PASS\n- Pytest: {summary_line}\n- Streamlit HTTP health: PASS (port {health['port']})\n- Git whitespace check: PASS\n\n## Live numerical verification\n\n| Engine | Target comparisons | Planet comparisons | Max target position residual | Max planet position residual |\n|---|---:|---:|---:|---:|\n| ASSIST | {science['engines']['assist']['target_comparisons']} | {science['engines']['assist']['planetary_comparisons']} | {science['engines']['assist']['maximum_target_position_residual_km']:.8g} km | {science['engines']['assist']['maximum_perturber_position_residual_km']:.8g} km |\n| REBOUND | {science['engines']['rebound']['target_comparisons']} | {science['engines']['rebound']['planetary_comparisons']} | {science['engines']['rebound']['maximum_target_position_residual_km']:.8g} km | {science['engines']['rebound']['maximum_perturber_position_residual_km']:.8g} km |\n\nBoth engines completed the 30-day JPL Horizons backtest and generated non-empty CSV and JSON exports. The measured residuals are model-to-model comparisons against JPL Horizons, not independent real-world prediction accuracy. The thresholds used here only detect gross regression.\n\n## Optional external services\n\n- JPL CAD: {science['optional_services'].get('jpl_cad', {}).get('status', 'not run')} - {science['optional_services'].get('jpl_cad', {}).get('message', '')}\n- JPL SBDB covariance: {science['optional_services'].get('jpl_sbdb_covariance', {}).get('status', 'not run')} - {science['optional_services'].get('jpl_sbdb_covariance', {}).get('message', '')}\n\n## V1 release boundary\n\nV1 covers user-entered known objects resolvable by JPL Horizons, numerical prediction with ASSIST or REBOUND, local encounter analysis, backtesting, exports, and the current Streamlit application. Final UI design and visual acceptance remain.\n\nNot included in this V1 claim: MPC NEOCP/PCCP live discovery, MPC orbit fallback, JPL Scout integration, automatic general-purpose covariance propagation for every prediction, or independent chronological blind validation. This is not an operational impact-warning system.\n\n## Reproduction\n\nRun `python solar_radar_v1_finalize.py` from the repository root. Full console output and machine-readable metrics were saved outside the repository at `{out_dir}`.\n'''

        # Apply docs only after every mandatory technical gate has passed.
        (root / "README.md").write_text(new_readme, encoding="utf-8")
        (root / "PROJECT_STATE.md").write_text(new_state, encoding="utf-8")
        new_report_path.write_text(report_md, encoding="utf-8")

        final_diff_check = git(root, "diff", "--check", check=False)
        if final_diff_check.returncode != 0:
            raise RuntimeError("Documentation update failed git diff --check:\n" + final_diff_check.stdout + final_diff_check.stderr)

        # Ensure only the three release-documentation paths will be committed.
        git(root, "add", "--", "README.md", "PROJECT_STATE.md", report_relative)
        staged = True
        staged_names = set(git(root, "diff", "--cached", "--name-only").stdout.splitlines())
        expected_names = {"README.md", "PROJECT_STATE.md", report_relative}
        if staged_names != expected_names:
            raise RuntimeError(
                "Unexpected staged paths; refusing release commit. Staged: "
                + ", ".join(sorted(staged_names))
            )

        commit_result = git(
            root,
            "commit",
            "-m",
            "Finalize Solar Radar V1 scientific core; UI acceptance remains",
            check=False,
        )
        if commit_result.returncode != 0:
            raise RuntimeError("Release documentation commit failed:\n" + commit_result.stdout + commit_result.stderr)
        staged = False
        commit_created = True
        final_head = git(root, "rev-parse", "--short", "HEAD").stdout.strip()
        summary["result"] = "PASS"
        summary["release_commit"] = final_head
        summary["release_report"] = report_relative
        summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        say("\n====================================================")
        say("SOLAR RADAR V1 SCIENTIFIC CORE: RELEASE GATE PASSED")
        say("====================================================")
        say(f"Commit: {final_head}")
        say(f"Report: {report_relative}")
        say("Remaining planned work: final UI design and visual acceptance.")
        say("V1 boundary: known objects resolved by JPL Horizons; not a discovery/impact-warning system.")
        if summary["warnings"]:
            say("Optional service warnings:")
            for warning in summary["warnings"]:
                say("  - " + warning)
        say(f"Full logs, JSON metrics and backtest exports: {out_dir}")
        status = git(root, "status", "--short").stdout.strip()
        say("\nRemaining Git status (untracked files intentionally preserved):")
        say(status or "clean")
        return 0

    except Exception as exc:
        summary["result"] = "FAILED"
        summary["failure"] = str(exc)
        summary["generated_at_utc"] = datetime.now(timezone.utc).isoformat()
        try:
            json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        except OSError:
            pass
        if staged and not commit_created:
            reset_paths = ["README.md", "PROJECT_STATE.md"]
            if new_report_path is not None:
                reset_paths.append(new_report_path.relative_to(root).as_posix())
            git(root, "reset", "-q", "HEAD", "--", *reset_paths, check=False)
        if not commit_created:
            for relative, content in backup.items():
                try:
                    (root / relative).write_text(content, encoding="utf-8")
                except OSError:
                    pass
            if new_report_path is not None and new_report_path.exists():
                try:
                    new_report_path.unlink()
                except OSError:
                    pass
        say("\n====================================================")
        say("V1 RELEASE GATE DID NOT PASS")
        say("====================================================")
        say(str(exc))
        say(f"No V1 release commit was created. Diagnostic JSON: {json_path}")
        say(f"Detailed log: {log_path}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
