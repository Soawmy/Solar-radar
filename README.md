# 🛰️ Solar Radar

Solar Radar is a Python/Streamlit application for physics-based small-body trajectory prediction. It obtains a target's barycentric state from JPL Horizons, propagates that state with ASSIST or REBOUND, and presents the computed samples in an interactive 3-D Solar System view.

> **Current status: V1 scientific core release gate passed (2026-12-04).** The V1 backend supports user-entered known objects resolved by JPL Horizons. Both numerical engines, live JPL backtests, automated tests, dependency checks, exports, and Streamlit startup passed. Final UI design and visual acceptance remain. This is not a new-object discovery feed or an operational warning system.

## What works

- JPL Horizons target-state retrieval at a selected UTC epoch (converted to JD TDB).
- N-body propagation through the existing ASSIST isolated worker or REBOUND engine.
- Numerical trajectory output: timestamps, barycentric positions and velocities, speed, and distance from the Sun when the Sun trajectory is available.
- CSV export of every computed target sample.
- Interactive Plotly 3-D scene with inner-system, full-system, and target-centred views; a time slider animates the actual integrated samples.
- Faint dotted osculating two-body orbit guides derived from each body's initial state. These are visual context only; solid tracks are the actual multi-body integration.
- Local simulated encounter analysis and an optional independent JPL CAD catalogue lookup.
- Historical backtesting and the stored Apophis covariance research viewer.

## Important scientific limitations

- **ASSIST and REBOUND have different perturber controls.** In REBOUND, the selected list determines the massive bodies integrated as gravitational sources. In ASSIST, the force model uses its own JPL ephemeris-based Sun, Moon, planets and 16 massive asteroids; the Solar Radar list only chooses which reference-body tracks are returned for display.
- **ASSIST physics labels are specific to its force model.** Its Newtonian setting removes the `GR_EIH` contribution only; the other configured ASSIST force terms remain active. The relativistic setting enables EIH corrections with the configured Sun/planet/Moon sources. Non-gravitational terms have no effect when the particle parameters are zero.
- **Resource guards:** each prediction is limited to 250,000 output samples, and each historical backtest is limited to 50 JPL comparison checkpoints. Requests above either limit are rejected before large output lists are allocated or checkpoint API requests begin.
- The bright solid trajectory is the engine's integrated output over the configured horizon. A 30-day run is not a complete orbital revolution.
- Dotted orbit guides are instantaneous two-body approximations from the initial state, not the numerical N-body prediction.
- JPL CAD is an independent catalogue reference. Its records are not a point-by-point validation of the local integrated trajectory.
- The current covariance page displays a separately stored Apophis research run. It is not automatically propagated from every current prediction.
- An integration completing successfully confirms that the numerical pipeline ran; it does not, by itself, establish prediction accuracy. Use the backtesting workflow for retrospective comparison.
- MPC NEOCP/PCCP discovery feeds, Scout, and SBDB orbit-element retrieval are not yet integrated into the main workflow.

## Run in GitHub Codespaces

The main app environment uses the pinned packages in `requirements.txt`:

```bash
python -m pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

ASSIST runs in a separate Python environment. The adapter looks by default for:

```text
~/.venvs/solar-radar-assist/bin/python
```

Install its direct dependencies from `requirements-assist.txt`; when available, use `requirements-assist.lock.txt` to reproduce the captured environment. See `ASSIST_ENVIRONMENT.md`. Set `SOLAR_RADAR_ASSIST_PYTHON` if your ASSIST interpreter is elsewhere. The worker also requires the local JPL planetary and small-body ephemerides. Keep those large ephemeris files outside Git.

## Tests

```bash
pytest -q
```

## Main workflow

1. Enter a small-body designation (for example `99942`).
2. Select an epoch, engine, physics model, horizon, and output interval in Mission Control.
3. Select **Generate prediction** or **Run prediction**.
4. Review the sample table and download the complete CSV in **Predict**.
5. Inspect solid integrated tracks, dotted osculating context guides, and the time slider in **3D Explorer**.
6. Review local encounters and optionally request JPL CAD references in **Encounters**.

## Main components

- `app.py`: Streamlit application and prediction workflow.
- `solar_radar/prediction.py`: JPL initial state → selected numerical engine.
- `solar_radar/assist_engine.py` + `scripts/assist_worker.py`: isolated ASSIST adapter/worker.
- `solar_radar/simulation.py`: REBOUND simulation engine.
- `solar_radar/horizons.py`: JPL Horizons state-vector retrieval.
- `solar_radar/encounters.py`: local closest-approach calculation on sampled trajectories.
- `solar_radar/sources/nasa.py`: JPL CAD reference retrieval.
- `solar_radar/visualization.py`: interactive 3-D trajectory and covariance figures.
