# PROJECT_STATE: Solar Radar

> The single source of truth for where the project stands. Update it at the end of every work session. Paste it into a new AI session first.

**Current phase:** 0 (scaffold) ✅ complete
**Last updated:** 2026-11-27
**Version:** 0.0.1

## Hard rules (never break)
1. No fake, sample or placeholder data in the app. Unimplemented work returns `Result.not_implemented(...)`. "Nothing found" returns `Result.empty(...)`.
2. No AI or ML orbit prediction. Trajectories come only from REBOUND integration.
3. No paid APIs and no API keys. Requests only (no astroquery).
4. Single Python app: Streamlit. No React, Node or FastAPI.
5. Every public function returns a `Result[T]` (`solar_radar/models.py`).
6. Every number keeps its source (the `source` field on each model).

## Physical conventions (decided)
| Item | Value |
|---|---|
| Units | AU, day, Msun (`sim.units`; G = 2.959122e-4 checked on REBOUND 5.2.3) |
| Frame | Solar System Barycentric, ecliptic J2000 (Horizons `CENTER='@0'`, `REF_PLANE='ECLIPTIC'`) |
| Time | JD in TDB (`timescales.utc_to_jd_tdb`) |
| Elements | Perihelion-based (q, e, i, Ω, ω, Tp): these work for comets with e ≥ 1 |
| Default integrator | IAS15. Also available: TRACE, MERCURIUS, WHFast (all four checked on REBOUND 5.2.3) |
| Default perturbers | Sun, 8 planets, Moon |

## Done in Phase 0
- [x] Folder structure, exact pins tested on Python 3.11
- [x] `Result` envelope + data models (SmallBody, OrbitalElements, StateVector, SimulationConfig, Trajectory, Encounter)
- [x] Module stubs with final signatures: mpc, nasa, orbits, horizons, simulation, prediction, encounters
- [x] Prediction pipeline logic (stops at the first stage that isn't OK and names it)
- [x] Plotly 3D view (plots only the data it is given)
- [x] Streamlit dashboard: 6 tabs, all showing honest empty states
- [x] 21 passing tests, including a headless AppTest of the dashboard

## Module status
| Module | Status | Phase |
|---|---|---|
| sources/mpc.py | stub | 1 |
| sources/nasa.py | stub | 1 |
| orbits.py | stub (blank input → EMPTY) | 1 |
| horizons.py | stub | 1 |
| simulation.py | stub | 2 |
| prediction.py | pipeline logic done, depends on stubs | 2 |
| encounters.py | stub | 3 |
| visualization.py | working | 4 polish |
| timescales.py | working + tested | done |

## Next: Phase 1 (data retrieval)
1. Verify every endpoint in `config.py` and set `verified=True` (all are unverified right now).
2. `horizons.get_state_vector`: VECTORS request, parse `$$SOE…$$EOE`, test against a known body.
3. `horizons.get_perturber_states`: batch the perturber list.
4. `nasa.fetch_sbdb_elements` and `nasa.fetch_scout`.
5. `mpc.fetch_neocp` and `mpc.fetch_pccp` (parse the tabular pages).
6. Cache HTTP responses to `data/cache/` with timestamps. Handle timeouts as `Status.ERROR`.
7. Tests: mock HTTP responses that were recorded from real API calls (fixtures, never made up).

## Open decisions / known limitations
- **Brand-new NEOCP objects may not exist in Horizons.** Fallback: build their state from Scout or MPC elements. Decide how in Phase 2.
- **Comet non-gravitational forces (A1/A2/A3) and GR are not modelled.** REBOUNDx (free) could add them later. That needs approval because it isn't in the current stack.
- **Orbit uncertainty:** Phase 3 could sample clones from the SBDB covariance. Not in scope yet.
- **Validation target (Phase 4):** compare simulated positions against Horizons for a well-known asteroid and report the error in km.

## Changelog
- 2026-11-27: Phase 0 scaffold created. Tested: pytest 21/21, Streamlit boots and health check passes.
