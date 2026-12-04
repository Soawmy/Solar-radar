"""Solar Radar: Streamlit dashboard.

Phase 0: every panel is wired to its real module, and each module honestly
reports that it is not implemented yet. No sample or placeholder data is shown.
Run with:  streamlit run app.py
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, time, timezone
from importlib import metadata
from pathlib import Path
import tempfile

import pandas as pd
import json
from pathlib import Path

import streamlit as st

from solar_radar import (
    PHASE,
    __version__,
    backtest_exports,
    backtesting,
    encounters,
    horizons,
    orbits,
    prediction,
    visualization,
)
from solar_radar.config import ENDPOINTS, FRAME, INTEGRATORS, TIME_SCALE, UNITS
from solar_radar.models import (Encounter, OrbitalElements, Result, SimulationConfig,
                                SmallBody, StateVector, Status, columns)
from solar_radar.sources import mpc, nasa
from solar_radar.timescales import utc_to_jd_tdb

st.set_page_config(page_title="Solar Radar", page_icon="🛰️", layout="wide")

LIBRARIES = ("streamlit", "rebound", "numpy", "scipy", "pandas", "plotly", "astropy", "requests")
STATUS_UI = {
    Status.NOT_IMPLEMENTED: (st.info, "⏳"),
    Status.EMPTY: (st.info, "∅"),
    Status.OK: (st.success, "✅"),
    Status.ERROR: (st.error, "⚠️"),
}


def show(result: Result, model: type | None = None) -> None:
    """Render a Result as it is: status, source, message, and its table (empty if no data)."""
    box, icon = STATUS_UI[result.status]
    box(f"{icon} **{result.source}**: {result.message}")
    st.caption(f"status `{result.status.value}` · checked {result.retrieved_at:%Y-%m-%d %H:%M:%S} UTC")
    if model is None:
        return
    rows = []
    if result.ok:
        rows = result.data if isinstance(result.data, list) else [result.data]
    df = pd.DataFrame([asdict(r) for r in rows], columns=columns(model))
    st.dataframe(df, hide_index=True, width="stretch")


def installed(pkg: str) -> str:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return "MISSING"


def export_download_bytes(report, exporter, suffix: str) -> bytes:
    """Create an export temporarily and return its contents for download."""
    with tempfile.TemporaryDirectory(prefix="solar-radar-export-") as directory:
        destination = Path(directory) / f"backtest.{suffix}"
        result = exporter(report, destination)

        if not result.ok or result.data is None:
            raise RuntimeError(result.message)

        return destination.read_bytes()


# ---------------- Sidebar: inputs ----------------
with st.sidebar:
    st.header("Target")
    designation = st.text_input("Designation", placeholder="e.g. 2024 YR4")
    epoch_date = st.date_input("Epoch (UTC, 00:00)", value=datetime.now(timezone.utc).date())
    epoch_jd = utc_to_jd_tdb(datetime.combine(epoch_date, time(0), tzinfo=timezone.utc))
    st.caption(f"JD {epoch_jd:.5f} {TIME_SCALE}")

    st.header("Simulation")

    physics_model = st.selectbox(
        "Physics model",
        options=["newtonian", "gr_full"],
        format_func=lambda value: {
            "newtonian": "Newtonian Gravity",
            "gr_full": "Newtonian + General Relativity",
        }[value],
        key="main_physics_model",
    )

    engine = st.selectbox(
        "Prediction engine",
        options=("rebound", "assist"),
        format_func=lambda value: {
            "rebound": "REBOUND (existing)",
            "assist": "ASSIST (JPL ephemeris)",
        }[value],
        help="ASSIST requires its isolated Python 3.12 environment and local JPL ephemerides.",
        key="main_prediction_engine",
    )

    # Load fitted Marsden parameters only for Apophis and only in ASSIST.
    normalized_designation = designation.strip().casefold()
    is_apophis = normalized_designation in {"99942", "apophis"}

    non_gravitational_parameters = (0.0, 0.0, 0.0)
    fitted_parameters_loaded = False

    if is_apophis and engine == "assist":
        cached_sbdb = (
            Path.home()
            / ".cache"
            / "solar-radar-assist"
            / "sbdb"
            / "99942_covariance.json"
        )

        if cached_sbdb.is_file():
            try:
                cached_data = json.loads(cached_sbdb.read_text())
                fitted = {}

                for item in cached_data.get("model_parameters", []):
                    if not isinstance(item, dict):
                        continue

                    name = str(item.get("name", "")).upper()
                    if name in {"A1", "A2", "A3"}:
                        fitted[name] = float(item["value"])

                if "A1" in fitted and "A2" in fitted:
                    non_gravitational_parameters = (
                        fitted["A1"],
                        fitted["A2"],
                        fitted.get("A3", 0.0),
                    )
                    fitted_parameters_loaded = True

            except (OSError, ValueError, TypeError, KeyError):
                fitted_parameters_loaded = False

    config = SimulationConfig(
        integrator=st.selectbox("Integrator", INTEGRATORS),
        horizon_days=st.number_input(
            "Horizon [days]", 1.0, 36525.0, 365.25, step=30.0
        ),
        output_step_days=st.number_input(
            "Output step [days]", 0.01, 365.0, 1.0
        ),
        physics_model=physics_model,
        engine=engine,
        non_gravitational_parameters=non_gravitational_parameters,
    )

    if is_apophis:
        if engine == "assist" and fitted_parameters_loaded:
            a1, a2, a3 = non_gravitational_parameters
            st.caption(
                "Apophis SBDB fitted parameters active: "
                f"A1={a1:.6e}, A2={a2:.6e}, A3={a3:.6e} AU/day²"
            )
        elif engine == "assist":
            st.warning(
                "Apophis SBDB fitted A1/A2 parameters were not loaded. "
                "ASSIST will use zero non-gravitational parameters."
            )
        else:
            st.caption(
                "Apophis fitted A1/A2 parameters are not applied "
                "while REBOUND is selected."
            )

    st.header("Data sources")
    for ep in ENDPOINTS.values():
        st.markdown(f"⚪ [{ep.name}]({ep.url}): not connected")

prediction_result: Result | None = st.session_state.get("prediction")

# ---------------- Main ----------------
st.title("🛰️ Solar Radar")
st.caption(f"v{__version__} · {PHASE} · units {UNITS} · {FRAME} · {TIME_SCALE}")

tabs = st.tabs(["New objects", "Orbit & state", "Simulation", "Encounters", "3D view", "Backtesting", "System", "Uncertainty"])

with tabs[0]:
    st.subheader("Newly reported objects")
    show(mpc.fetch_neocp(), SmallBody)
    show(mpc.fetch_pccp(), SmallBody)
    show(nasa.fetch_scout(), SmallBody)

with tabs[1]:
    st.subheader(f"Target: {designation or 'none'}")
    show(orbits.get_orbit(designation), OrbitalElements)
    show(horizons.get_state_vector(designation, epoch_jd), StateVector)

with tabs[2]:
    st.subheader("N-body prediction")
    st.json(asdict(config), expanded=False)
    if st.button("Run prediction", type="primary"):
        prediction_result = prediction.predict(designation, epoch_jd, config)
        st.session_state["prediction"] = prediction_result
    if prediction_result is None:
        st.caption("No prediction run yet.")
    else:
        show(prediction_result)

with tabs[3]:
    st.subheader("Close approaches")

    if prediction_result is None or not prediction_result.ok:
        show(
            Result.empty(
                encounters.SOURCE,
                "No trajectory available: run a prediction first.",
            ),
            Encounter,
        )
    else:
        output = prediction_result.data

        if not output.target_trajectories:
            show(
                Result.empty(
                    encounters.SOURCE,
                    "No target trajectory available.",
                ),
                Encounter,
            )
        else:
            show(
                encounters.find_close_approaches(
                    output.target_trajectories[0],
                    output.perturber_trajectories,
                ),
                Encounter,
            )

    st.markdown("**Reference for validation (JPL CAD)**")
    show(nasa.fetch_close_approach_reference(designation), Encounter)

with tabs[4]:
    if prediction_result and prediction_result.ok:
        output = prediction_result.data

        trajectories = (
            output.perturber_trajectories
            + output.target_trajectories
        )
    else:
        trajectories = []

    st.plotly_chart(
        visualization.trajectory_figure(trajectories),
        width="stretch",
    )

with tabs[5]:
    st.subheader("Historical backtesting")
    st.caption(
        "Compare an independently propagated asteroid trajectory "
        "against JPL Horizons reference states."
    )

    backtest_today = datetime.now(timezone.utc).date()
    default_backtest_date = min(epoch_date, backtest_today)

    left, right = st.columns(2)

    with left:
        backtest_designation = st.text_input(
            "Asteroid designation",
            value=designation,
            key="backtest_designation",
        )

        backtest_start_date = st.date_input(
            "Starting date (UTC, 00:00)",
            value=default_backtest_date,
            max_value=backtest_today,
            key="backtest_start_date",
        )

        backtest_horizon = st.number_input(
            "Prediction horizon [days]",
            min_value=1.0,
            max_value=36525.0,
            value=30.0,
            step=1.0,
            key="backtest_horizon",
        )

    with right:
        backtest_output_step = st.number_input(
            "Simulation output interval [days]",
            min_value=0.01,
            max_value=365.0,
            value=0.25,
            step=0.25,
            key="backtest_output_step",
        )

        backtest_checkpoint_interval = st.number_input(
            "JPL comparison interval [days]",
            min_value=0.25,
            max_value=36525.0,
            value=5.0,
            step=1.0,
            key="backtest_checkpoint_interval",
        )

        st.selectbox(
            "Integrator",
            options=["ias15"],
            index=0,
            key="backtest_integrator",
        )

        backtest_physics_model = st.selectbox(
            "Physics model",
            options=["newtonian", "gr_full"],
            format_func=lambda value: {
                "newtonian": "Newtonian gravity",
                "gr_full": "Newtonian + General Relativity",
            }[value],
            key="backtest_physics_model",
        )

    st.caption(
        "IAS15 is the implemented integrator. Select Newtonian gravity "
        "or Newtonian gravity with REBOUNDx first-order relativistic corrections. "
        "GR mode requires REBOUNDx."
    )

    checkpoint_days = []
    next_day = float(backtest_checkpoint_interval)

    while next_day < float(backtest_horizon) - 1e-9:
        checkpoint_days.append(round(next_day, 10))
        next_day += float(backtest_checkpoint_interval)

    if (
        not checkpoint_days
        or abs(checkpoint_days[-1] - float(backtest_horizon)) > 1e-9
    ):
        checkpoint_days.append(float(backtest_horizon))

    current_backtest_signature = (
        backtest_designation.strip(),
        backtest_start_date.isoformat(),
        float(backtest_horizon),
        float(backtest_output_step),
        tuple(checkpoint_days),
        "ias15",
        backtest_physics_model,
    )

    if st.button(
        "Run historical backtest",
        type="primary",
        key="run_historical_backtest",
    ):
        if not backtest_designation.strip():
            backtest_result = Result(
                Status.ERROR,
                "Historical backtesting",
                "Enter an asteroid designation first.",
            )
        else:
            backtest_epoch = utc_to_jd_tdb(
                datetime.combine(
                    backtest_start_date,
                    time(0),
                    tzinfo=timezone.utc,
                )
            )

            backtest_config = SimulationConfig(
                integrator="ias15",
                horizon_days=float(backtest_horizon),
                output_step_days=float(backtest_output_step),
                physics_model=backtest_physics_model,
            )

            with st.spinner(
                "Running gravitational simulation and retrieving JPL references..."
            ):
                backtest_result = backtesting.run_backtest(
                    designation=backtest_designation.strip(),
                    start_epoch_jd_tdb=backtest_epoch,
                    config=backtest_config,
                    checkpoint_days=checkpoint_days,
                )

        st.session_state["backtest_result"] = backtest_result
        st.session_state["backtest_signature"] = current_backtest_signature

    stored_backtest = st.session_state.get("backtest_result")

    if stored_backtest is None:
        st.info("Configure an experiment and select Run historical backtest.")
    elif st.session_state.get("backtest_signature") != current_backtest_signature:
        st.info("The experiment settings have changed. Run the backtest again.")
    elif not stored_backtest.ok:
        show(stored_backtest)
    else:
        report = stored_backtest.data
        show(stored_backtest)
        st.caption(f"Physics model: {report.physics_model}")

        st.subheader("Error summary")

        metrics = st.columns(4)
        metrics[0].metric(
            "Average position error",
            f"{report.average_position_error_km:.3f} km",
        )
        metrics[1].metric(
            "Maximum position error",
            f"{report.maximum_position_error_km:.3f} km",
        )
        metrics[2].metric(
            "Average velocity error",
            f"{report.average_velocity_error_km_s * 1_000_000:.3f} mm/s",
        )
        metrics[3].metric(
            "Maximum velocity error",
            f"{report.maximum_velocity_error_km_s * 1_000_000:.3f} mm/s",
        )

        comparison_frame = pd.DataFrame([
            {
                "Day after start": point.day_after_start,
                "Position error (km)": point.position_error_km,
                "Velocity error (mm/s)": (
                    point.velocity_error_km_s * 1_000_000
                ),
            }
            for point in report.points
        ])

        st.subheader("Position error over time")
        st.line_chart(
            comparison_frame,
            x="Day after start",
            y="Position error (km)",
            width="stretch",
        )

        st.subheader("Velocity error over time")
        st.line_chart(
            comparison_frame,
            x="Day after start",
            y="Velocity error (mm/s)",
            width="stretch",
        )

        st.subheader("Comparison data")
        st.dataframe(
            comparison_frame,
            hide_index=True,
            width="stretch",
        )


        if report.perturber_points:
            st.subheader("Planetary ephemeris validation")

            planetary_frame = pd.DataFrame([
                {
                    "Body": point.designation,
                    "Day after start": point.day_after_start,
                    "Position error (km)": point.position_error_km,
                    "Velocity error (mm/s)": (
                        point.velocity_error_km_s * 1_000_000
                    ),
                }
                for point in report.perturber_points
            ])

            planetary_metrics = st.columns(2)

            planetary_metrics[0].metric(
                "Maximum planetary position error",
                f"{report.maximum_perturber_position_error_km:.3f} km",
            )

            planetary_metrics[1].metric(
                "Maximum planetary velocity error",
                (
                    f"{report.maximum_perturber_velocity_error_km_s * 1_000_000:.3f} "
                    "mm/s"
                ),
            )

            planetary_summary = (
                planetary_frame.groupby("Body", as_index=False)
                .agg(
                    Average_position_error_km=(
                        "Position error (km)", "mean"
                    ),
                    Maximum_position_error_km=(
                        "Position error (km)", "max"
                    ),
                    Maximum_velocity_error_mm_s=(
                        "Velocity error (mm/s)", "max"
                    ),
                )
            )

            st.subheader("Error by massive body")
            st.dataframe(
                planetary_summary,
                hide_index=True,
                width="stretch",
            )

            st.subheader("Planetary position error over time")
            planetary_chart = planetary_frame.pivot(
                index="Day after start",
                columns="Body",
                values="Position error (km)",
            )

            st.line_chart(
                planetary_chart,
                width="stretch",
            )

            with st.expander("Detailed planetary comparisons"):
                st.dataframe(
                    planetary_frame.sort_values(
                        ["Body", "Day after start"]
                    ),
                    hide_index=True,
                    width="stretch",
                )

        safe_designation = "".join(
            character
            if character.isalnum() or character in "-_"
            else "_"
            for character in report.designation
        )

        filename = (
            f"{safe_designation}_"
            f"{backtest_start_date.isoformat()}_"
            f"{backtest_horizon:g}d"
        )

        try:
            csv_bytes = export_download_bytes(
                report,
                backtest_exports.export_csv,
                "csv",
            )
            json_bytes = export_download_bytes(
                report,
                backtest_exports.export_json,
                "json",
            )

            download_columns = st.columns(2)

            download_columns[0].download_button(
                "Download CSV",
                data=csv_bytes,
                file_name=f"{filename}.csv",
                mime="text/csv",
            )

            download_columns[1].download_button(
                "Download JSON",
                data=json_bytes,
                file_name=f"{filename}.json",
                mime="application/json",
            )

        except (OSError, RuntimeError, ValueError) as exc:
            st.error(f"Could not prepare report downloads: {exc}")


with tabs[6]:
    st.subheader("Environment")
    st.dataframe(pd.DataFrame({"library": LIBRARIES, "version": [installed(p) for p in LIBRARIES]}),
                 hide_index=True, width="stretch")
    st.subheader("Endpoints")
    st.dataframe(pd.DataFrame([asdict(e) for e in ENDPOINTS.values()]), hide_index=True, width="stretch")



with tabs[7]:
    st.subheader("Position uncertainty")

    selected_target = designation.strip().casefold()

    if selected_target not in {"99942", "apophis"}:
        st.info(
            "The currently available covariance report is for Apophis "
            "(99942). Enter 99942 or Apophis in the target field to view it."
        )
    else:
        report_path = (
            Path.home()
            / ".cache"
            / "solar-radar-assist"
            / "apophis_uncertainty_90d.json"
        )

        if not report_path.is_file():
            st.warning(
                "No saved Apophis covariance report was found. "
                "Run the covariance propagation workflow first."
            )
        else:
            try:
                uncertainty_report = json.loads(report_path.read_text())

                if str(uncertainty_report.get("target")) != "99942":
                    raise ValueError(
                        "The saved covariance report is not for Apophis."
                    )

                results = uncertainty_report.get("results", [])
                if not results:
                    raise ValueError(
                        "The covariance report contains no forecast samples."
                    )

                first_epoch = float(results[0]["epoch_jd_tdb"])
                first_covariance_day = float(
                    results[0]["days_since_covariance_epoch"]
                )

                days_from_start = [
                    float(item["days_since_covariance_epoch"])
                    - first_covariance_day
                    for item in results
                ]

                st.caption(
                    "Saved ASSIST covariance forecast for Apophis. "
                    f"Model: {uncertainty_report.get('physics_model', 'unknown')}. "
                    f"Start epoch: JD TDB {first_epoch:.8f}."
                )

                st.info(
                    "This is a separate stored covariance run. Its epoch and "
                    "mean trajectory are not automatically overlaid on the "
                    "currently selected prediction."
                )

                selected_index = st.selectbox(
                    "Forecast step",
                    options=list(range(len(results))),
                    format_func=lambda index: (
                        f"+{days_from_start[index]:.0f} days"
                    ),
                    key="uncertainty_forecast_index",
                )

                selected_result = results[selected_index]
                axes = selected_result["uncertainty"][
                    "principal_axes_1sigma_km"
                ]

                metric_columns = st.columns(3)
                metric_columns[0].metric(
                    "Largest 1σ axis",
                    f"{float(axes[0]):.3f} km",
                )
                metric_columns[1].metric(
                    "Middle 1σ axis",
                    f"{float(axes[1]):.3f} km",
                )
                metric_columns[2].metric(
                    "Smallest 1σ axis",
                    f"{float(axes[2]):.3f} km",
                )

                st.markdown("#### 3D position uncertainty")
                st.plotly_chart(
                    visualization.uncertainty_figure(
                        uncertainty_report,
                        selected_index,
                    ),
                    width="stretch",
                )

                st.markdown("#### Uncertainty over the forecast")
                st.plotly_chart(
                    visualization.uncertainty_growth_figure(
                        uncertainty_report
                    ),
                    width="stretch",
                )

                with st.expander("Covariance model details"):
                    st.json(
                        {
                            "engine": uncertainty_report.get("engine"),
                            "physics_model": uncertainty_report.get(
                                "physics_model"
                            ),
                            "planetary_ephemeris": Path(
                                uncertainty_report.get(
                                    "planetary_ephemeris", ""
                                )
                            ).name,
                            "small_body_ephemeris": Path(
                                uncertainty_report.get(
                                    "asteroid_ephemeris", ""
                                )
                            ).name,
                            "active_forces": uncertainty_report.get(
                                "active_forces"
                            ),
                            "variational_parameters": uncertainty_report.get(
                                "variational_parameters"
                            ),
                        },
                        expanded=False,
                    )

            except (
                OSError,
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
            ) as exc:
                st.error(
                    "Could not display the uncertainty report: "
                    f"{type(exc).__name__}: {exc}"
                )
