# PROJECT_STATE: Solar Radar

**Current status:** V0.2.0 scientific preview; main prediction workflow is wired into the Streamlit UI.
**Last updated:** 2026-12-04
**Current branch:** `feature/jpl-horizons`

## Product objective

A no-paid-API, physics-based asteroid trajectory application. JPL Horizons supplies an initial state; ASSIST or REBOUND performs the numerical propagation; Plotly displays the computed trajectory and its context. No AI/ML-generated positions are permitted.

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
