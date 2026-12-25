# PROJECT_STATE: Solar Radar

**Current status:** React/FastAPI remediation in progress on the requested fix branch.
**Last updated:** 2026-12-25
**Current branch:** `fix/complete-solar-radar-remediation`

## Product objective

A no-paid-API, physics-based asteroid trajectory application. JPL Horizons supplies an initial state; ASSIST or REBOUND performs the numerical propagation; the React/Three.js interface displays the computed trajectory and its context. A Streamlit interface remains a legacy fallback. No AI/ML-generated positions are permitted.

## Implemented

- [x] JPL Horizons barycentric target-state retrieval at a selected TDB epoch.
- [x] ASSIST isolated Python worker adapter and REBOUND simulation engine.
- [x] Newtonian and configured GR physics paths.
- [x] Prediction pipeline from Horizons state to a `SimulationOutput` containing target and perturber trajectories.
- [x] Local closest-approach search on sampled trajectories.
- [x] Interactive 3-D scene with inner/full/target-centred focus, actual integrated tracks, time slider, and explicitly labelled two-body osculating context guides.
- [x] Prediction output summary, initial/mid/final state preview, distance chart, and full target-trajectory CSV export.
- [x] JPL CAD API reference lookup, kept separate from local encounter results.
- [x] Backtesting framework and stored Apophis covariance research display.
- [x] V5 Apophis historical source audit and compact DOU orbit parser/catalogue.

## Not yet implemented / not release claims

- [ ] MPC NEOCP/PCCP live discovery feeds.
- [ ] MPC orbit fallback for bodies not resolvable by Horizons.
- [ ] JPL Scout integration.
- [ ] JPL SBDB orbit-element and covariance retrieval as a general per-target workflow.
- [ ] Live covariance propagation automatically coupled to every current prediction.
- [ ] Independent chronological blind validation using historically available observations only.

## Physical and data conventions

| Item | Convention |
|---|---|
| Units | AU, day, solar mass |
| Reference frame | Solar System barycentric, ecliptic J2000 |
| Time | JD TDB for integration |
| Main integrator | IAS15 |
| Initial state | JPL Horizons vector at selected epoch |
| Prediction | ASSIST or REBOUND numerical integration |

## Scientific interpretation

- Solid 3-D paths are actual integrated sample segments over the selected forecast horizon.
- Dotted full-orbit curves in the 3-D view are instantaneous osculating two-body guides computed from the first state sample. They are context, not N-body integration output.
- JPL CAD results are external catalogue references, not proof that the local trajectory matches JPL's orbit solution.
- Stored Apophis covariance output is not automatically tied to arbitrary live predictions.
- A successful integration is not a statement of independently validated future accuracy.

## Git workflow

Every meaningful validated checkpoint must be committed before starting the next one. Stage only files related to that checkpoint. Keep local MPC archives, downloaded ephemerides, generated caches and logs outside Git unless there is a specific reason to version them.


## V1 scientific core release gate

**Result:** PASS on 2026-12-04.

- Automated test suite: 136 passed, 2 warnings in 7.75s
- Main Python dependency check: PASS
- ASSIST environment: Python 3.12.3, ASSIST 1.2.3, REBOUND 4.6.0; dependency lock and local JPL ephemerides verified
- Live target: `2024 YR4`, 30-day forecast, 0.25-day output interval
- ASSIST target/planetary comparisons: 3 / 30; maximum position residuals 0.00993491 km / 0.00241022 km
- REBOUND target/planetary comparisons: 3 / 30; maximum position residuals 0.00892208 km / 10.0028 km
- CSV and JSON backtest exports: PASS for both engines
- Streamlit server health endpoint: PASS
- Full machine-readable and detailed report: `reports/releases/solar_radar_v1_backend_release_gate_20261204T192516Z.md` (external run logs/exports are under the user's home directory)

Residual thresholds in this gate are gross regression checks, not a claim of real-world forecast accuracy or independent blind validation.

## V1 scope boundary

V1 is a **known-object prediction and analysis application**: the user supplies a designation that JPL Horizons can resolve. The following remain outside this V1 release scope: MPC NEOCP/PCCP live discovery, MPC orbit fallback, JPL Scout integration, automatic general-purpose covariance propagation coupled to every prediction, and independent chronological blind validation. The app must not be presented as a discovery radar or an operational impact-warning system.
