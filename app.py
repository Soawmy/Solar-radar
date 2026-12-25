"""Solar Radar: physics-based asteroid trajectory prediction dashboard."""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, time, timezone
from importlib import metadata
from pathlib import Path
import json
import tempfile

import numpy as np
import pandas as pd
import streamlit as st
from astropy.time import Time

from solar_radar import __version__, backtest_exports, backtesting, encounters, horizons, prediction, visualization
from solar_radar.config import (
    AU_KM,
    DEFAULT_ENGINE,
    DEFAULT_INTEGRATOR,
    DEFAULT_PHYSICS_MODEL,
    DEFAULT_PERTURBERS,
    ENDPOINTS,
    FRAME,
    SECONDS_PER_DAY,
    TIME_SCALE,
    UNITS,
    load_object_nongrav_parameters,
)
from solar_radar.models import Result, SimulationConfig, Status
from solar_radar.sources import nasa
from solar_radar.timescales import utc_to_jd_tdb
from solar_radar import orbit_scene
from solar_radar.limits import (
    MAX_BACKTEST_CHECKPOINTS,
    MAX_OUTPUT_SAMPLES,
    build_backtest_checkpoint_days,
    output_sample_count,
)


st.set_page_config(
    page_title="Solar Radar",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp { background: radial-gradient(ellipse at 68% -12%, #17243b 0%, #0a1020 42%, #070b14 100%); }
      [data-testid="stAppViewContainer"] .main .block-container { max-width: 1540px; padding-top: 1.55rem; padding-bottom: 3rem; }
      [data-testid="stSidebar"] { background: linear-gradient(180deg, #0d1525 0%, #0a101d 100%); border-right: 1px solid rgba(148,163,184,.14); }
      [data-testid="stMetric"] { background: linear-gradient(145deg, rgba(24,38,61,.88), rgba(13,22,38,.9)); border: 1px solid rgba(148,163,184,.16); padding: 14px 16px; border-radius: 13px; }
      [data-testid="stMetricLabel"] { color: #9fb0c8; }
      [data-testid="stMetricValue"] { color: #f8fafc; }
      div.stButton > button[kind="primary"] { border: 1px solid #ff6b83; background: linear-gradient(120deg,#f04462,#fa6b62); color: white; font-weight: 700; border-radius: 10px; min-height: 2.8rem; box-shadow: 0 8px 26px rgba(240,68,98,.19); }
      div.stButton > button { border-radius: 9px; }
      [data-testid="stTabs"] button { font-weight: 650; }
      [data-testid="stExpander"] { border-color: rgba(148,163,184,.18); border-radius: 10px; }
      .sr-eyebrow { color:#91a6c4; text-transform:uppercase; letter-spacing:.14em; font-size:.72rem; font-weight:700; }
      .sr-subtitle { color:#aab8ca; font-size:.93rem; margin-top:-.6rem; }
      .sr-panel { border:1px solid rgba(148,163,184,.17); background:linear-gradient(145deg,rgba(20,32,52,.84),rgba(12,20,34,.86)); border-radius:15px; padding:18px 20px; }
      .sr-muted { color:#94a3b8; font-size:.86rem; }
      .sr-status { color:#cbd5e1; font-size:.82rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


LIBRARIES = ("streamlit", "rebound", "reboundx", "numpy", "scipy", "pandas", "plotly", "astropy", "requests")


def installed(package: str) -> str:
    try:
        return metadata.version(package)
    except metadata.PackageNotFoundError:
        return "MISSING"


def _config_signature(designation: str, epoch_jd_tdb: float, config: SimulationConfig) -> tuple:
    return (
        designation.strip().casefold(),
        round(float(epoch_jd_tdb), 9),
        config.engine,
        config.integrator,
        float(config.horizon_days),
        float(config.output_step_days),
        tuple(config.perturbers),
        float(config.ias15_epsilon),
        config.physics_model,
        tuple(config.non_gravitational_parameters),
    )


def _status_message(result: Result, *, label: str | None = None) -> None:
    heading = label or result.source
    message = f"**{heading}:** {result.message}"
    if result.ok:
        st.success(message)
    elif result.status is Status.EMPTY:
        st.info(message)
    elif result.status is Status.NOT_IMPLEMENTED:
        st.warning(message)
    else:
        st.error(message)
    st.caption(f"status `{result.status.value}` · checked {result.retrieved_at:%Y-%m-%d %H:%M:%S} UTC")


def _run_prediction(designation: str, epoch_jd_tdb: float, config: SimulationConfig, signature: tuple) -> None:
    if not designation.strip():
        st.session_state["prediction"] = Result.empty("Prediction pipeline", "Enter an asteroid designation first.")
        st.session_state["prediction_signature"] = signature
        return
    with st.spinner("Retrieving the real JPL Horizons state and integrating the trajectory…"):
        result = prediction.predict(designation.strip(), epoch_jd_tdb, config)
    st.session_state["prediction"] = result
    st.session_state["prediction_signature"] = signature
    st.session_state["prediction_generated_at"] = datetime.now(timezone.utc)
    st.session_state["prediction_config"] = asdict(config)
    st.session_state["prediction_target_designation"] = designation.strip()
    st.session_state["prediction_epoch_jd_tdb"] = float(epoch_jd_tdb)
    if result.ok:
        st.toast("Prediction completed. Results are ready.", icon="🛰️")


def _current_prediction(signature: tuple):
    result = st.session_state.get("prediction")
    stored_signature = st.session_state.get("prediction_signature")
    if result is None:
        return None, False
    return result, stored_signature == signature


def _target_trajectory(output):
    trajectories = getattr(output, "target_trajectories", None)
    if not trajectories:
        return None
    return trajectories[0]


def _prediction_dataframe(target, output) -> pd.DataFrame:
    times = np.asarray(target.times_jd_tdb, dtype=float)
    positions = np.asarray(target.positions_au, dtype=float)
    velocities = np.asarray(target.velocities_au_per_day, dtype=float)
    sun = next(
        (item for item in output.perturber_trajectories if item.designation.strip().casefold() == "sun"),
        None,
    )
    if sun is not None and len(sun.times_jd_tdb) == len(times) and np.allclose(sun.times_jd_tdb, times, atol=1e-8, rtol=0):
        sun_positions = np.asarray(sun.positions_au, dtype=float)
        distances = np.linalg.norm(positions - sun_positions, axis=1)
        distance_label = "Distance from Sun [AU]"
    else:
        distances = np.linalg.norm(positions, axis=1)
        distance_label = "Barycentric radius [AU]"

    return pd.DataFrame({
        "Forecast day": times - times[0],
        "JD TDB": times,
        "X [AU]": positions[:, 0],
        "Y [AU]": positions[:, 1],
        "Z [AU]": positions[:, 2],
        "VX [AU/day]": velocities[:, 0],
        "VY [AU/day]": velocities[:, 1],
        "VZ [AU/day]": velocities[:, 2],
        "Speed [km/s]": np.linalg.norm(velocities, axis=1) * AU_KM / SECONDS_PER_DAY,
        distance_label: distances,
    })


def _render_prediction_results(result: Result) -> None:
    _status_message(result, label="Prediction")
    if not result.ok:
        return

    run_config = st.session_state.get("prediction_config", {})
    run_target = st.session_state.get("prediction_target_designation", "")
    run_epoch = st.session_state.get("prediction_epoch_jd_tdb")
    if run_config:
        with st.expander("Inputs used for this prediction", expanded=False):
            st.write(f"**Target:** {run_target or 'Unknown'}")
            if run_epoch is not None:
                st.write(f"**Initial epoch:** {Time(run_epoch, format='jd', scale='tdb').utc.isot} UTC")
            st.write(f"**Engine:** {str(run_config.get('engine', 'unknown')).upper()}")
            st.write(f"**Physics:** {run_config.get('physics_model', 'unknown')}")
            st.write(f"**Integrator:** {run_config.get('integrator', 'unknown')}")
            st.write(f"**Forecast:** {run_config.get('horizon_days', '—')} days")
            st.write(f"**Output interval:** {run_config.get('output_step_days', '—')} days")
            if run_config.get("engine") == "assist":
                st.write(f"**ASSIST reference tracks:** {', '.join(run_config.get('perturbers', []))}")
                st.caption(
                    "These are the ephemeris tracks returned for display; ASSIST's built-in "
                    "force model is not limited to this selection."
                )
            else:
                st.write(f"**REBOUND integrated perturbers:** {', '.join(run_config.get('perturbers', []))}")
            st.write(f"**IAS15 tolerance:** {run_config.get('ias15_epsilon', '—')}")

    output = result.data
    target = _target_trajectory(output)
    if target is None:
        st.error("The engine returned success but no target trajectory. This result cannot be visualized.")
        return

    try:
        frame = _prediction_dataframe(target, output)
    except (TypeError, ValueError, AttributeError) as exc:
        st.error(f"The prediction output could not be interpreted: {type(exc).__name__}: {exc}")
        return

    sample_count = len(frame)
    horizon = float(frame["Forecast day"].iloc[-1])
    step = float(np.median(np.diff(frame["Forecast day"]))) if sample_count > 1 else 0.0
    initial_speed = float(frame["Speed [km/s]"].iloc[0])
    final_speed = float(frame["Speed [km/s]"].iloc[-1])
    distance_column = next(column for column in frame.columns if column.startswith("Distance from Sun") or column.startswith("Barycentric radius"))
    initial_distance = float(frame[distance_column].iloc[0])
    final_distance = float(frame[distance_column].iloc[-1])

    st.markdown("#### Prediction summary")
    metrics = st.columns(4)
    metrics[0].metric("Trajectory samples", f"{sample_count:,}")
    metrics[1].metric("Integrated horizon", f"{horizon:.2f} days")
    distance_metric_label = "Final heliocentric distance" if distance_column.startswith("Distance from Sun") else "Final barycentric radius"
    metrics[2].metric(distance_metric_label, f"{final_distance:.6f} AU", delta=f"{final_distance - initial_distance:+.6f} AU")
    metrics[3].metric("Final speed", f"{final_speed:.4f} km/s", delta=f"{final_speed - initial_speed:+.4f} km/s")
    st.caption(f"Output interval: {step:g} days · Reference frame: {target.frame} · The table and CSV contain the numerical states returned by the integrator.")

    st.markdown("#### Trajectory data")
    sample_indices = sorted(set((0, sample_count // 2, sample_count - 1)))
    preview = frame.iloc[sample_indices].copy()
    preview["Forecast point"] = ["Start" if i == 0 else "End" if i == sample_count - 1 else "Midpoint" for i in sample_indices]
    cols = ["Forecast point", "Forecast day", "JD TDB", "X [AU]", "Y [AU]", "Z [AU]", "VX [AU/day]", "VY [AU/day]", "VZ [AU/day]", "Speed [km/s]"]
    st.dataframe(preview[cols], hide_index=True, width="stretch")

    st.markdown(f"#### {distance_column} over the forecast")
    distance_frame = frame[["Forecast day", distance_column]].rename(columns={distance_column: "Distance [AU]"}).set_index("Forecast day")
    st.line_chart(distance_frame, height=235, width="stretch")

    csv_data = frame.to_csv(index=False).encode("utf-8")
    safe_designation = "".join(c if c.isalnum() or c in "-_" else "_" for c in target.designation)
    st.download_button(
        "Download full trajectory CSV",
        data=csv_data,
        file_name=f"{safe_designation}_trajectory_{horizon:g}d.csv",
        mime="text/csv",
        key="download_prediction_csv",
    )


def _render_encounter_result(result: Result, *, title: str) -> None:
    st.markdown(f"#### {title}")
    _status_message(result, label=title)
    if result.ok and result.data:
        rows = [asdict(item) for item in result.data]
        table = pd.DataFrame(rows)
        if "time_jd_tdb" in table.columns:
            table["date_utc"] = [Time(value, format="jd", scale="tdb").utc.isot for value in table["time_jd_tdb"]]
            table = table[["designation", "body", "date_utc", "distance_au", "relative_speed_km_s", "time_jd_tdb"]]
        st.dataframe(table, hide_index=True, width="stretch")
    elif result.status is Status.OK:
        st.info("The source returned no records for this interval and threshold.")


def export_download_bytes(report, exporter, suffix: str) -> bytes:
    with tempfile.TemporaryDirectory(prefix="solar-radar-export-") as directory:
        destination = Path(directory) / f"backtest.{suffix}"
        result = exporter(report, destination)
        if not result.ok or result.data is None:
            raise RuntimeError(result.message)
        return destination.read_bytes()


# ---------------- Sidebar: prediction inputs ----------------
with st.sidebar:
    st.markdown("<div class='sr-eyebrow'>Mission control</div>", unsafe_allow_html=True)
    st.header("Prediction target")

    designation = st.text_input(
        "Asteroid designation",
        placeholder="Enter an asteroid or comet designation",
        key="mission_control_target_v2",
    )
    designation = designation.strip()
    epoch_date = st.date_input("Initial epoch · UTC", value=datetime.now(timezone.utc).date(), key="prediction_epoch")
    epoch_jd = utc_to_jd_tdb(datetime.combine(epoch_date, time(0), tzinfo=timezone.utc))
    st.caption(f"JD TDB · {epoch_jd:.6f}")

    st.divider()
    st.header("Physics configuration")
    engine = st.selectbox(
        "Prediction engine",
        options=("assist", "rebound"),
        index=0,
        format_func=lambda value: "ASSIST · JPL ephemerides" if value == "assist" else "REBOUND · local N-body",
        key="prediction_engine",
    )
    physics_model = st.selectbox(
        "Physics model",
        options=("gr_full", "newtonian"),
        index=1 if DEFAULT_PHYSICS_MODEL == "newtonian" else 0,
        format_func=(
            (lambda value: "Newtonian + EIH relativity" if value == "gr_full" else "Newtonian · EIH disabled")
            if engine == "assist"
            else (lambda value: "Newtonian + REBOUNDx gr_full" if value == "gr_full" else "Newtonian point-mass gravity")
        ),
        key="prediction_physics",
    )
    if engine == "assist":
        st.caption(
            "ASSIST keeps its standard ephemeris force terms active. The Newtonian setting "
            "disables only GR_EIH; the relativistic setting enables EIH corrections for "
            "the Sun, planets and Moon."
        )
    else:
        st.caption(
            "REBOUND integrates the selected massive bodies as point-mass perturbers. "
            "The relativistic option adds REBOUNDx gr_full."
        )
    integrator = st.selectbox("Integrator", options=(DEFAULT_INTEGRATOR,), key="prediction_integrator")
    horizon_days = st.number_input("Forecast horizon · days", min_value=1.0, max_value=36525.0, value=30.0, step=1.0, key="prediction_horizon")
    output_step_days = st.number_input("Output interval · days", min_value=0.01, max_value=30.0, value=0.25, step=0.25, key="prediction_step")
    if engine == "assist":
        perturber_control_label = "ASSIST reference-body tracks"
        perturber_control_help = (
            "Chooses which JPL ephemeris body tracks Solar Radar retrieves and displays. "
            "It does not switch ASSIST force sources on or off: ASSIST's force model uses "
            "the Sun, Moon, planets and 16 massive asteroids, plus its configured force terms. "
            "Keep Sun selected for a plotted Sun-distance series."
        )
    else:
        perturber_control_label = "REBOUND gravitational perturbers"
        perturber_control_help = (
            "Selects the massive Solar System bodies integrated as gravitational sources by REBOUND. "
            "The Sun is required."
        )
    selected_perturbers = st.multiselect(
        perturber_control_label,
        options=list(DEFAULT_PERTURBERS),
        default=list(DEFAULT_PERTURBERS),
        key="prediction_perturbers",
        help=perturber_control_help,
    )
    ias15_epsilon = st.number_input(
        "IAS15 accuracy · ε",
        min_value=1e-14,
        max_value=1e-6,
        value=1e-9,
        step=1e-10,
        format="%.1e",
        key="prediction_ias15_epsilon",
        help="Smaller values request tighter IAS15 integration accuracy at increased computational cost.",
    )
    if "Sun" not in selected_perturbers:
        if engine == "assist":
            st.error("Select Sun to retrieve its reference track and calculate distance from the Sun.")
        else:
            st.error("The Sun is required as a REBOUND gravitational perturber. Select Sun to enable predictions.")

    normalized_designation = designation.strip().casefold()
    non_grav = (0.0, 0.0, 0.0)
    non_grav_provenance = None
    if normalized_designation in {"99942", "apophis"} and engine == "assist":
        loaded_parameters, _ = load_object_nongrav_parameters(designation)
        if loaded_parameters is not None:
            non_grav = loaded_parameters.values_au_day2
            non_grav_provenance = loaded_parameters

    config = SimulationConfig(
        integrator=integrator,
        horizon_days=float(horizon_days),
        output_step_days=float(output_step_days),
        perturbers=tuple(selected_perturbers),
        ias15_epsilon=float(ias15_epsilon),
        physics_model=physics_model,
        engine=engine,
        non_gravitational_parameters=non_grav,
        non_gravitational_provenance=non_grav_provenance,
    )
    try:
        requested_prediction_samples = output_sample_count(
            config.horizon_days, config.output_step_days
        )
        prediction_limit_error = None
    except ValueError as exc:
        requested_prediction_samples = None
        prediction_limit_error = str(exc)
        st.error(prediction_limit_error)
    if prediction_limit_error is None:
        st.caption(
            f"Requested output samples: {requested_prediction_samples:,} "
            f"(limit {MAX_OUTPUT_SAMPLES:,})."
        )
    if normalized_designation in {"99942", "apophis"}:
        if non_grav_provenance is not None:
            st.success(
                "Apophis fitted A1/A2 loaded from "
                f"{non_grav_provenance.source}, solution {non_grav_provenance.solution_date}; "
                f"epoch JD TDB {non_grav_provenance.epoch_jd_tdb:.5f}, "
                f"{non_grav_provenance.units}. {non_grav_provenance.a3_applicability}."
            )
        else:
            st.caption(
                "No validated JPL SBDB non-gravitational model is active. "
                "REBOUND does not implement A1/A2/A3."
            )

    st.divider()
    st.markdown("<div class='sr-eyebrow'>Live data services</div>", unsafe_allow_html=True)
    st.markdown("[JPL Horizons](https://ssd.jpl.nasa.gov/horizons/) · state vectors")
    st.markdown("[JPL CAD](https://ssd-api.jpl.nasa.gov/doc/cad.html) · close-approach references")
    st.markdown("[JPL SBDB](https://ssd.jpl.nasa.gov/tools/sbdb_lookup.html) · orbit data")
    st.caption("Network requests are made only when you run a prediction or request a reference lookup.")

signature = _config_signature(designation, epoch_jd, config)


# ---------------- Header ----------------
st.markdown("<div class='sr-eyebrow'>Asteroid tracking · orbital prediction · scientific analysis</div>", unsafe_allow_html=True)
st.title("🛰️ Solar Radar")
st.markdown("<div class='sr-subtitle'>Physics-based small-body trajectory prediction using JPL data, ASSIST and REBOUND.</div>", unsafe_allow_html=True)
st.write("")

page_overview, page_predict, page_3d, page_encounters, page_state, page_backtest, page_uncertainty, page_system = st.tabs([
    "Overview", "Results", "3D Explorer", "Encounters", "Orbit & State", "Backtesting", "Uncertainty", "System",
])


# ---------------- Overview ----------------
with page_overview:
    left, right = st.columns([1.55, 1], gap="large")
    with left:
        with st.container(border=True):
            st.markdown("<div class='sr-eyebrow'>Mission overview</div>", unsafe_allow_html=True)
            st.markdown("## Predict an asteroid's path through the Solar System")
            st.markdown("Select a designation and epoch in Mission Control, choose the physics model, then run a numerical integration. Solar Radar will display the calculated state samples and make the same result available in the 3D Explorer and encounter analysis.")
            if st.button(
                "Generate prediction",
                type="primary",
                key="generate_prediction_overview",
                use_container_width=True,
                disabled=(
                    not designation.strip()
                    or "Sun" not in config.perturbers
                    or prediction_limit_error is not None
                ),
            ):
                _run_prediction(designation, epoch_jd, config, signature)
            st.caption("The prediction starts from a real JPL Horizons state vector. The trajectory is produced by the selected numerical engine.")
    with right:
        with st.container(border=True):
            st.markdown("<div class='sr-eyebrow'>Selected inputs · live from Mission Control</div>", unsafe_allow_html=True)
            st.markdown(f"### {designation.strip() or 'No target selected'}")
            st.caption("These values come directly from the editable controls in the left sidebar; changing a control updates this panel.")
            st.write(f"**Epoch:** {epoch_date.isoformat()} UTC")
            st.write(f"**Engine:** {'ASSIST' if engine == 'assist' else 'REBOUND'}")
            st.write(f"**Physics:** {'Newtonian + GR' if physics_model == 'gr_full' else 'Newtonian'}")
            st.write(f"**Integrator:** {integrator.upper()} · IAS15 ε {ias15_epsilon:.1e}")
            st.write(f"**Forecast:** {horizon_days:g} days · {output_step_days:g}-day output")
            if config.engine == "assist":
                st.write(f"**ASSIST reference tracks ({len(config.perturbers)}):** {', '.join(config.perturbers)}")
            else:
                st.write(f"**REBOUND gravitational perturbers ({len(config.perturbers)}):** {', '.join(config.perturbers)}")

    stored, is_current = _current_prediction(signature)
    if stored is None:
        st.info("No prediction has been generated in this session yet. Select a target and press Generate prediction.")
    elif not is_current:
        st.warning("The target or simulation settings changed after the last run. Generate a new prediction to refresh the results.")
    elif stored.ok:
        target = _target_trajectory(stored.data)
        if target is not None:
            times = np.asarray(target.times_jd_tdb, dtype=float)
            pos = np.asarray(target.positions_au, dtype=float)
            vel = np.asarray(target.velocities_au_per_day, dtype=float)
            a, b, c, d = st.columns(4)
            a.metric("Prediction status", "Completed")
            b.metric("Trajectory samples", f"{len(times):,}")
            c.metric("Forecast horizon", f"{times[-1] - times[0]:.1f} days")
            d.metric("Final speed", f"{np.linalg.norm(vel[-1]) * AU_KM / SECONDS_PER_DAY:.3f} km/s")
            st.caption("The complete numerical output is available in Results. Use the 3D Explorer to inspect the integrated path.")
    else:
        _status_message(stored, label="Most recent prediction")

    st.markdown("#### Workflow")
    workflow = st.columns(3)
    workflow[0].markdown("**01 · Retrieve**\n\nGet the target's barycentric state from JPL Horizons.")
    workflow[1].markdown("**02 · Integrate**\n\nPropagate the target with ASSIST or REBOUND.")
    workflow[2].markdown("**03 · Inspect**\n\nReview trajectory samples, 3D motion and close approaches.")


# ---------------- Prediction results ----------------
with page_predict:
    st.subheader("Prediction results")
    st.caption("This page displays the most recent numerical integration. There is one prediction action in Solar Radar: use Generate prediction on Overview. This page never starts a second run.")

    stored, is_current = _current_prediction(signature)
    if stored is None:
        st.info("No prediction has been generated in this session. Open Overview and select Generate prediction.")
    elif not is_current:
        st.warning("The target or simulation settings changed after the last run. Return to Overview and select Generate prediction to refresh the result.")
    else:
        _render_prediction_results(stored)


# ---------------- 3-D Explorer ----------------
with page_3d:
    st.subheader("3D Solar System Explorer")
    st.caption("The display is translated to the Sun's starting position for a readable heliocentric view. The stored simulation states remain barycentric ecliptic J2000.")
    stored, is_current = _current_prediction(signature)
    view_left, view_right = st.columns([1, 2])
    with view_left:
        focus_label = st.selectbox(
            "Camera focus",
            options=("Inner Solar System", "Full Solar System", "Asteroid-centred"),
            index=0,
            help="Inner view focuses on the Sun through Mars. Full view includes every integrated perturber. Asteroid-centred translates the scene to the target's starting position.",
            key="trajectory_focus_mode",
        )
        camera_label = st.selectbox(
            "Camera angle",
            options=("Oblique", "Top-down", "Edge-on", "Side view"),
            index=0,
            key="trajectory_camera_mode",
        )
    with view_right:
        st.caption("Solid tracks are the actual integrated prediction samples. Faint dotted curves are osculating two-body orbit guides calculated from the initial state for visual context, not substitutes for the N-body forecast. Use the timeline to move through the prediction; marker sizes and vertical scale are exaggerated for readability.")

    if stored is None or not is_current or not stored.ok:
        st.plotly_chart(orbit_scene.trajectory_figure([], animate=False), width="stretch", config={"displaylogo": False, "scrollZoom": True})
        if stored is not None and not is_current:
            st.warning("The current settings differ from the last successful prediction. Run a new prediction to update this view.")
    else:
        output = stored.data
        trajectories = list(output.perturber_trajectories) + list(output.target_trajectories)
        focus = {
            "Inner Solar System": "inner",
            "Full Solar System": "full",
            "Asteroid-centred": "target",
        }[focus_label]
        try:
            fig = orbit_scene.trajectory_figure(
                trajectories,
                focus_mode=focus,
                target_designation=designation,
                animate=True,
                camera_mode=camera_label.lower().replace(' ', '-'),
            )
            st.plotly_chart(
                fig,
                width="stretch",
                config={
                    "displaylogo": False,
                    "scrollZoom": True,
                    "responsive": True,
                    "displayModeBar": True,
                },
            )
            target = _target_trajectory(output)
            if target is not None:
                st.caption(
                    f"Showing {len(trajectories)} integrated bodies · {len(target.times_jd_tdb):,} time samples · "
                    f"+{target.times_jd_tdb[-1] - target.times_jd_tdb[0]:.2f} days. "
                    "Bright solid lines are actual N-body integration samples; dotted/dashed loops are "
                    "two-body osculating orbit guides for context. The scene is translated to the Sun's "
                    "initial position for display; source states remain barycentric ecliptic J2000. "
                    "Planet and Sun marker sizes are enlarged and are not to scale."
                )
        except (TypeError, ValueError, AttributeError) as exc:
            st.error(f"Could not render the trajectory scene: {type(exc).__name__}: {exc}")


# ---------------- Encounters ----------------
with page_encounters:
    st.subheader("Close-approach analysis")
    st.caption("Solar Radar scans the simulated target path against the simulated massive-body trajectories. JPL CAD is an independent catalogue reference, not the source of the local scan.")
    threshold = st.number_input("Local encounter threshold · AU", min_value=0.0001, max_value=5.0, value=0.05, step=0.01, format="%.4f", key="encounter_threshold")
    stored, is_current = _current_prediction(signature)
    if stored is None or not is_current or not stored.ok:
        st.info("Generate a prediction first. Encounter calculations use the trajectory samples from that run.")
        if stored is not None and not is_current:
            st.warning("The current configuration differs from the saved simulation.")
    else:
        target = _target_trajectory(stored.data)
        others = list(stored.data.perturber_trajectories)
        if target is None:
            st.error("The saved prediction has no target trajectory.")
        else:
            local_result = encounters.find_close_approaches(target, others, threshold_au=float(threshold))
            _render_encounter_result(local_result, title="Solar Radar · simulated encounters")
            start_jd = float(target.times_jd_tdb[0])
            end_jd = float(target.times_jd_tdb[-1])
            st.divider()
            st.markdown("#### Independent JPL CAD reference")
            st.caption("JPL CAD reports catalogue close approaches for the selected designation and forecast date range. It is not a validation of every point in the local N-body trajectory.")
            if st.button("Fetch JPL CAD reference", key="fetch_jpl_cad", disabled=not designation.strip()):
                with st.spinner("Querying the JPL Close-Approach Data API…"):
                    cad_result = nasa.fetch_close_approach_reference(
                        designation.strip(),
                        start_jd,
                        end_jd,
                        dist_max_au=max(float(threshold), 0.05),
                        body="ALL",
                    )
                st.session_state["cad_result"] = cad_result
                st.session_state["cad_signature"] = (designation.strip().casefold(), start_jd, end_jd, max(float(threshold), 0.05))
            cad_result = st.session_state.get("cad_result")
            cad_signature = st.session_state.get("cad_signature")
            expected_cad_signature = (designation.strip().casefold(), start_jd, end_jd, max(float(threshold), 0.05))
            if cad_result is not None and cad_signature == expected_cad_signature:
                _render_encounter_result(cad_result, title="JPL CAD · external catalogue reference")
            elif cad_result is not None:
                st.info("CAD settings changed. Fetch a fresh JPL reference for this prediction.")


# ---------------- Orbit & state ----------------
with page_state:
    st.subheader("JPL Horizons · target state vector")
    st.caption("Retrieve the selected body's actual barycentric position and velocity at the chosen epoch.")
    if st.button("Fetch state vector from JPL Horizons", key="fetch_state_vector"):
        with st.spinner("Requesting the state vector from JPL Horizons…"):
            state_result = horizons.get_state_vector(designation.strip(), epoch_jd)
        st.session_state["state_vector_result"] = state_result
        st.session_state["state_vector_signature"] = (designation.strip().casefold(), round(epoch_jd, 9))
    state_result = st.session_state.get("state_vector_result")
    state_signature = (designation.strip().casefold(), round(epoch_jd, 9))
    if state_result is None:
        st.info("Select a target and fetch its state vector. The prediction workflow also retrieves this state automatically.")
    elif st.session_state.get("state_vector_signature") != state_signature:
        st.warning("The target or epoch changed. Fetch the state vector again.")
    elif not state_result.ok:
        _status_message(state_result, label="JPL Horizons")
    else:
        _status_message(state_result, label="JPL Horizons")
        state = state_result.data
        position = np.asarray(state.position_au, dtype=float)
        velocity = np.asarray(state.velocity_au_per_day, dtype=float)
        metrics = st.columns(3)
        metrics[0].metric("Barycentric radius", f"{np.linalg.norm(position):.8f} AU")
        metrics[1].metric("Speed", f"{np.linalg.norm(velocity) * AU_KM / SECONDS_PER_DAY:.6f} km/s")
        metrics[2].metric("Epoch", f"JD TDB {state.epoch_jd_tdb:.6f}")
        st.dataframe(pd.DataFrame([{
            "Designation": state.designation,
            "Epoch JD TDB": state.epoch_jd_tdb,
            "X [AU]": position[0], "Y [AU]": position[1], "Z [AU]": position[2],
            "VX [AU/day]": velocity[0], "VY [AU/day]": velocity[1], "VZ [AU/day]": velocity[2],
            "Reference frame": state.frame,
            "Source": state.source,
        }]), hide_index=True, width="stretch")


# ---------------- Historical backtesting ----------------
with page_backtest:
    st.subheader("Historical backtesting")
    st.caption("Compare a separately propagated trajectory against JPL Horizons reference states. This is a retrospective model comparison, not automatically a blind test.")
    today = datetime.now(timezone.utc).date()
    default_date = min(epoch_date, today)
    left, right = st.columns(2)
    with left:
        bt_designation = st.text_input("Backtest asteroid designation", value=designation, key="bt_designation")
        bt_date = st.date_input("Starting date · UTC", value=default_date, max_value=today, key="bt_start_date")
        bt_horizon = st.number_input("Backtest horizon · days", min_value=1.0, max_value=36525.0, value=30.0, step=1.0, key="bt_horizon")
    with right:
        bt_step = st.number_input("Simulation output interval · days", min_value=0.01, max_value=365.0, value=0.25, step=0.25, key="bt_step")
        bt_checkpoint = st.number_input("JPL comparison interval · days", min_value=0.25, max_value=36525.0, value=5.0, step=1.0, key="bt_checkpoint")
        bt_physics = st.selectbox("Backtest physics", options=("newtonian", "gr_full"), format_func=lambda value: "Newtonian gravity" if value == "newtonian" else "Newtonian + General Relativity", key="bt_physics")
    backtest_input_error = None
    try:
        # Fail before allocating a large checkpoint list or starting JPL requests.
        output_sample_count(float(bt_horizon), float(bt_step))
        checkpoints = list(
            build_backtest_checkpoint_days(float(bt_horizon), float(bt_checkpoint))
        )
    except ValueError as exc:
        checkpoints = []
        backtest_input_error = str(exc)
        st.warning(f"Backtest cannot run: {backtest_input_error}")
    bt_signature = (bt_designation.strip(), bt_date.isoformat(), float(bt_horizon), float(bt_step), tuple(checkpoints), bt_physics, backtest_input_error)

    if st.button(
        "Run historical backtest",
        type="primary",
        key="run_historical_backtest",
        disabled=backtest_input_error is not None or not bt_designation.strip(),
    ):
        if not bt_designation.strip():
            bt_result = Result(Status.ERROR, "Historical backtesting", "Enter an asteroid designation first.")
        else:
            bt_epoch = utc_to_jd_tdb(datetime.combine(bt_date, time(0), tzinfo=timezone.utc))
            bt_config = SimulationConfig(integrator="ias15", horizon_days=float(bt_horizon), output_step_days=float(bt_step), physics_model=bt_physics, engine="rebound")
            with st.spinner("Running the independent trajectory and retrieving JPL reference states…"):
                bt_result = backtesting.run_backtest(
                    designation=bt_designation.strip(),
                    start_epoch_jd_tdb=bt_epoch,
                    config=bt_config,
                    checkpoint_days=checkpoints,
                )
        st.session_state["backtest_result"] = bt_result
        st.session_state["backtest_signature"] = bt_signature

    bt_result = st.session_state.get("backtest_result")
    if bt_result is None:
        st.info("Configure a test and select Run historical backtest.")
    elif st.session_state.get("backtest_signature") != bt_signature:
        st.info("Settings changed since the previous backtest. Run it again to refresh the result.")
    elif not bt_result.ok:
        _status_message(bt_result, label="Historical backtesting")
    else:
        report = bt_result.data
        _status_message(bt_result, label="Historical backtesting")
        st.caption(f"Physics model: {report.physics_model}")
        metrics = st.columns(4)
        metrics[0].metric("Average position error", f"{report.average_position_error_km:.3f} km")
        metrics[1].metric("Maximum position error", f"{report.maximum_position_error_km:.3f} km")
        metrics[2].metric("Average velocity error", f"{report.average_velocity_error_km_s * 1_000_000:.3f} mm/s")
        metrics[3].metric("Maximum velocity error", f"{report.maximum_velocity_error_km_s * 1_000_000:.3f} mm/s")
        comparison = pd.DataFrame([{
            "Day after start": point.day_after_start,
            "Position error [km]": point.position_error_km,
            "Velocity error [mm/s]": point.velocity_error_km_s * 1_000_000,
        } for point in report.points])
        st.line_chart(comparison.set_index("Day after start")["Position error [km]"], height=230)
        st.dataframe(comparison, hide_index=True, width="stretch")
        safe = "".join(character if character.isalnum() or character in "-_" else "_" for character in report.designation)
        filename = f"{safe}_{bt_date.isoformat()}_{bt_horizon:g}d"
        try:
            c1, c2 = st.columns(2)
            c1.download_button("Download backtest CSV", data=export_download_bytes(report, backtest_exports.export_csv, "csv"), file_name=f"{filename}.csv", mime="text/csv")
            c2.download_button("Download backtest JSON", data=export_download_bytes(report, backtest_exports.export_json, "json"), file_name=f"{filename}.json", mime="application/json")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not prepare backtest downloads: {exc}")


# ---------------- Uncertainty ----------------
with page_uncertainty:
    st.subheader("Position uncertainty")
    st.caption("The stored Apophis covariance forecast is a separate research result. It is not automatically bound to the latest prediction unless the epochs and covariance source are explicitly matched.")
    if normalized_designation not in {"99942", "apophis"}:
        st.info("The available stored covariance report is for Apophis (99942). Enter 99942 or Apophis to inspect it.")
    else:
        report_path = Path.home() / ".cache" / "solar-radar-assist" / "apophis_uncertainty_90d.json"
        if not report_path.is_file():
            st.warning("No saved Apophis covariance report was found in the local research cache.")
        else:
            try:
                uncertainty_report = json.loads(report_path.read_text())
                if str(uncertainty_report.get("target")) != "99942":
                    raise ValueError("The saved covariance report is not for Apophis.")
                results = uncertainty_report.get("results", [])
                if not results:
                    raise ValueError("The covariance report contains no forecast samples.")
                first_day = float(results[0]["days_since_covariance_epoch"])
                forecast_days = [float(item["days_since_covariance_epoch"]) - first_day for item in results]
                selected_index = st.select_slider("Forecast step", options=list(range(len(results))), value=0, format_func=lambda index: f"+{forecast_days[index]:.0f} days", key="uncertainty_forecast_index")
                axes = results[selected_index]["uncertainty"]["principal_axes_1sigma_km"]
                metrics = st.columns(3)
                metrics[0].metric("Largest 1σ axis", f"{float(axes[0]):.3f} km")
                metrics[1].metric("Middle 1σ axis", f"{float(axes[1]):.3f} km")
                metrics[2].metric("Smallest 1σ axis", f"{float(axes[2]):.3f} km")
                st.plotly_chart(visualization.uncertainty_figure(uncertainty_report, selected_index), use_container_width=True)
                st.plotly_chart(visualization.uncertainty_growth_figure(uncertainty_report), use_container_width=True)
                st.info("These axes describe a one-sigma covariance scale. They are not a 68.3% joint 3-D confidence ellipsoid.")
                with st.expander("Covariance provenance and force model"):
                    st.json({key: uncertainty_report.get(key) for key in ("engine", "physics_model", "planetary_ephemeris", "asteroid_ephemeris", "active_forces", "variational_parameters", "covariance_epoch_jd_tdb", "solution_date")}, expanded=False)
            except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                st.error(f"Could not display the uncertainty report: {type(exc).__name__}: {exc}")


# ---------------- System ----------------
with page_system:
    st.subheader("System health and data provenance")
    st.caption(f"Solar Radar v{__version__} · numerical units {UNITS} · frame {FRAME} · time scale {TIME_SCALE}")
    st.markdown("#### Installed libraries")
    st.dataframe(pd.DataFrame({"Library": LIBRARIES, "Version": [installed(package) for package in LIBRARIES]}), hide_index=True, width="stretch")
    st.markdown("#### External data sources")
    source_rows = [
        {"Service": "JPL Horizons", "Purpose": "Initial target and state vectors", "Access": "On prediction / state-vector request", "URL": ENDPOINTS["jpl_horizons"].url},
        {"Service": "JPL CAD", "Purpose": "Independent close-approach catalogue", "Access": "On request from Encounters", "URL": ENDPOINTS["jpl_cad"].url},
        {"Service": "JPL SBDB", "Purpose": "Orbit elements and covariance metadata", "Access": "Stored research workflows / future integration", "URL": ENDPOINTS["jpl_sbdb"].url},
        {"Service": "ASSIST", "Purpose": "N-body propagation with JPL small-body and planetary ephemerides", "Access": "Local isolated Python environment", "URL": "https://github.com/matthewholman/assist"},
    ]
    st.dataframe(pd.DataFrame(source_rows), hide_index=True, width="stretch")
    st.markdown("#### Scientific interpretation")
    st.markdown("- Prediction coordinates are barycentric ecliptic J2000 in AU and AU/day, on the TDB time scale.\n- The 3D viewer displays the numerical sample interval requested; it does not draw unsimulated full orbital periods.\n- A successful integration demonstrates numerical execution, not independent predictive accuracy. Use Backtesting for a retrospective reference comparison.\n- JPL CAD results are a separate external catalogue and should not be confused with locally calculated encounters.")
