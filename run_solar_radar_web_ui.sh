#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
API_PID=""
WEB_PID=""

cleanup() {
  trap - INT TERM EXIT
  [[ -n "$WEB_PID" ]] && kill "$WEB_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && kill "$API_PID" 2>/dev/null || true
  [[ -n "$WEB_PID" ]] && wait "$WEB_PID" 2>/dev/null || true
  [[ -n "$API_PID" ]] && wait "$API_PID" 2>/dev/null || true
}
trap cleanup INT TERM EXIT

if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
  echo "Frontend dependencies are missing. Run: cd frontend && npm install"
  exit 2
fi

if ! python -c 'import fastapi, uvicorn' >/dev/null 2>&1; then
  echo "FastAPI/Uvicorn are missing. Run: python -m pip install -r requirements.txt"
  exit 2
fi

if python - <<'PY' >/dev/null 2>&1
import urllib.request
urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=1)
PY
then
  echo "Port 8000 is already serving something. Stop it before running this launcher."
  exit 3
fi

if python - <<'PY' >/dev/null 2>&1
import urllib.request
urllib.request.urlopen('http://127.0.0.1:3000', timeout=1)
PY
then
  echo "Port 3000 is already serving something. Stop it before running this launcher."
  exit 3
fi

echo "Starting Solar Radar Python API on port 8000..."
cd "$ROOT"
python -m uvicorn solar_radar.api:app --host 0.0.0.0 --port 8000 --log-level info &
API_PID=$!

API_READY=0
for _ in $(seq 1 45); do
  if ! kill -0 "$API_PID" 2>/dev/null; then
    echo "Python API exited during startup. Check the traceback above."
    exit 4
  fi
  if python - <<'PY' >/dev/null 2>&1
import urllib.request
with urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=1) as r:
    assert r.status == 200
PY
  then
    API_READY=1
    break
  fi
  sleep 1
done

if [[ "$API_READY" -ne 1 ]]; then
  echo "Python API did not become healthy on port 8000."
  exit 5
fi

echo "Python API healthy: http://127.0.0.1:8000/api/v1/health"
echo "Starting React + Three.js interface on port 3000..."
cd "$ROOT/frontend"
npm run dev -- --host 0.0.0.0 --port 3000 --strictPort &
WEB_PID=$!

sleep 2
if ! kill -0 "$WEB_PID" 2>/dev/null; then
  echo "Vite exited during startup. Check the output above."
  exit 6
fi

echo
echo "================================================"
echo "SOLAR RADAR WEB UI IS RUNNING"
echo "Open the Codespaces forwarded port 3000."
echo "API is on port 8000 and is proxied through Vite."
echo "Keep both ports private in Codespaces."
echo "Press Ctrl+C here to stop both services."
echo "================================================"

# Keep the launcher attached and stop the other service if either process exits.
while kill -0 "$API_PID" 2>/dev/null && kill -0 "$WEB_PID" 2>/dev/null; do
  sleep 2
done
if ! kill -0 "$API_PID" 2>/dev/null; then
  echo "Python API stopped unexpectedly."
  exit 7
fi
if ! kill -0 "$WEB_PID" 2>/dev/null; then
  echo "Vite stopped unexpectedly."
  exit 8
fi
