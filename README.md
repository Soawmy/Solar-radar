# 🛰️ Solar Radar

Solar Radar is a small scientific app in Python. It finds asteroids and comets that were reported recently, gets their orbits from public catalogs, runs **real gravitational N-body simulations** with REBOUND and shows their future paths in 3D.

> **Status: Phase 0 (scaffold).** The dashboard runs, but no astronomy is implemented yet. Every panel says plainly what is missing. See `PROJECT_STATE.md`.

## Principles
- **No fake data.** If a stage isn't built, or has nothing to show, the UI says so and leaves its table empty.
- **Physics only.** Trajectories come from numerical integration, never from AI or ML models.
- **Free public data only.** MPC and NASA/JPL APIs, with no keys and no paid services.
- **One Python app.** Streamlit only: no React, Node or FastAPI.

## Stack
Python 3.11 · Streamlit · REBOUND · NumPy · SciPy · Pandas · Plotly · Astropy · Requests · Pytest

## Structure
```
solar-radar/
├── app.py                    # Streamlit dashboard
├── requirements.txt          # exact pins, tested on Python 3.11
├── pytest.ini
├── PROJECT_STATE.md          # current phase, decisions, next steps
├── .streamlit/config.toml    # dark theme
├── solar_radar/
│   ├── config.py             # endpoints, units, frame, integrators
│   ├── models.py             # Result envelope + typed data contracts
│   ├── timescales.py         # UTC → JD (TDB) via Astropy
│   ├── sources/mpc.py        # MPC: NEOCP, PCCP, orbits
│   ├── sources/nasa.py       # JPL: Scout, SBDB, CAD
│   ├── orbits.py             # orbit retrieval (SBDB, then MPC)
│   ├── horizons.py           # Horizons state vectors
│   ├── simulation.py         # REBOUND N-body engine
│   ├── prediction.py         # full pipeline, stops at first failing stage
│   ├── encounters.py         # close-approach analysis
│   └── visualization.py      # Plotly 3D
└── tests/                    # contracts, time scales, viz, app smoke test
```

## Run
```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py               # http://localhost:8501
pytest                             # 21 tests
```

## Data sources (free, public)
MPC NEO Confirmation Page · MPC Possible Comet Confirmation Page · MPC Orbits API · JPL Scout · JPL SBDB · JPL CAD (used only to check our results) · JPL Horizons.

## Roadmap
| Phase | Scope |
|---|---|
| 0 ✅ | Scaffold, contracts, honest empty dashboard |
| 1 | Data retrieval: MPC, Scout, SBDB, Horizons, with caching and error states |
| 2 | REBOUND N-body simulation from Horizons barycentric states |
| 3 | Prediction and close-encounter analysis, checked against JPL CAD |
| 4 | 3D visualization polish and accuracy report against Horizons |
