# ASSIST worker environment

- Python observed: `3.12.3`
- ASSIST: `1.2.3`
- REBOUND: `4.6.0`
- NumPy: `2.5.5`
- Default interpreter: `~/.venvs/solar-radar-assist/bin/python`
- Ephemerides remain outside Git under `~/.cache/solar-radar-assist/ephemeris/`.

Install direct dependencies with `python -m pip install -r requirements-assist.txt`. For a fully pinned recreation of this captured environment, use `python -m pip install -r requirements-assist.lock.txt`.
