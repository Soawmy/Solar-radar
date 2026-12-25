# Solar Radar

Solar Radar is a scientific small-body trajectory application. The primary web interface is React + Three.js, served by a FastAPI backend. A Streamlit interface remains available as a legacy/fallback interface until feature parity is reached.

The application retrieves real JPL Horizons states and propagates them with ASSIST or REBOUND. It does not provide an operational collision-warning, discovery, or probability-of-impact service.

## Scientific limitations

- ASSIST uses JPL ephemeris force terms. Newtonian mode disables only `GR_EIH`; it does not become a separately implemented two-body model.
- REBOUND uses selected point-mass perturbers and the configured integrator. It is not scientifically identical to ASSIST.
- The 3-D view exaggerates object sizes and compresses radial distances. It is visual context, not a physical scale model.
- Dashed orbit rings are approximate JPL J2000 reference geometry. Live planet positions come from JPL Horizons.
- Local close approaches come from the numerical trajectory. JPL CAD records are catalogue references, not impact evidence.
- General covariance propagation is not yet complete for arbitrary targets. No uncertainty cloud or probability is fabricated.

## React and FastAPI startup

```bash
python -m pip install -r requirements.txt
cd frontend
npm install
npm run dev
```

In another terminal:

```bash
python -m uvicorn solar_radar.api:app --host 127.0.0.1 --port 8000
```

Vite is configured on port 3000 and proxies `/api` to port 8000. The combined launcher is:

```bash
./run_solar_radar_web_ui.sh
```

Keep the API private unless deployment authentication and an authenticated reverse proxy are configured. CORS allowlists are not authentication.

Set private deployment origins explicitly:

```bash
export SOLAR_RADAR_CORS_ORIGINS="http://localhost:3000,http://127.0.0.1:3000"
```

Do not place credentials in `frontend/.env*` or `VITE_*` variables.

## ASSIST environment

ASSIST uses a separate interpreter by default:

```text
~/.venvs/solar-radar-assist/bin/python
```

Set `SOLAR_RADAR_ASSIST_PYTHON` to override it. Planetary and small-body ephemerides must be available locally. See `ASSIST_ENVIRONMENT.md`. `requirements-assist.lock.txt` records one captured environment; it is not a substitute for preserving ASSIST package compatibility with the active runtime.

## Legacy Streamlit interface

The Streamlit interface is a fallback for existing research workflows:

```bash
python -m pip install -r requirements.txt
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

## Tests

```bash
pytest -q
cd frontend
npm run typecheck
npm test
npm run build
python -m compileall -q app.py solar_radar tests
```

Normal CI is offline: tests mock external JPL services and do not require live NASA connectivity.

## License

A software license decision remains outstanding and has not been made.
