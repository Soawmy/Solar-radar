"""Solar Radar: Streamlit dashboard.

Phase 0: every panel is wired to its real module, and each module honestly
reports that it is not implemented yet. No sample or placeholder data is shown.
Run with:  streamlit run app.py
"""
from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, time, timezone
from importlib import metadata

import pandas as pd
import streamlit as st

from solar_radar import PHASE, __version__, encounters, horizons, orbits, prediction, visualization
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


# ---------------- Sidebar: inputs ----------------
with st.sidebar:
    st.header("Target")
    designation = st.text_input("Designation", placeholder="e.g. 2024 YR4")
    epoch_date = st.date_input("Epoch (UTC, 00:00)", value=datetime.now(timezone.utc).date())
    epoch_jd = utc_to_jd_tdb(datetime.combine(epoch_date, time(0), tzinfo=timezone.utc))
    st.caption(f"JD {epoch_jd:.5f} {TIME_SCALE}")

    st.header("Simulation")
    config = SimulationConfig(
        integrator=st.selectbox("Integrator", INTEGRATORS),
        horizon_days=st.number_input("Horizon [days]", 1.0, 36525.0, 365.25, step=30.0),
        output_step_days=st.number_input("Output step [days]", 0.01, 365.0, 1.0),
    )

    st.header("Data sources")
    for ep in ENDPOINTS.values():
        st.markdown(f"⚪ [{ep.name}]({ep.url}): not connected")

prediction_result: Result | None = st.session_state.get("prediction")

# ---------------- Main ----------------
st.title("🛰️ Solar Radar")
st.caption(f"v{__version__} · {PHASE} · units {UNITS} · {FRAME} · {TIME_SCALE}")

tabs = st.tabs(["New objects", "Orbit & state", "Simulation", "Encounters", "3D view", "System"])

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
    st.subheader("Environment")
    st.dataframe(pd.DataFrame({"library": LIBRARIES, "version": [installed(p) for p in LIBRARIES]}),
                 hide_index=True, width="stretch")
    st.subheader("Endpoints")
    st.dataframe(pd.DataFrame([asdict(e) for e in ENDPOINTS.values()]), hide_index=True, width="stretch")
