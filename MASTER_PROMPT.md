# MASTER_PROMPT — Cricket Score Predictor

## Goal
Build a T20 / IPL First-Innings Cricket Score Predictor trained on real ball-by-ball Kaggle IPL data (`patrickb1912/ipl-complete-dataset-20082020`), using match-grouped train/test splitting to prevent intra-match leakage, paired with a Stadium Telemetry UI and Three.js 3D Scoring Surface.

## Architecture
- `scripts/fetch_data.py`: Downloads `patrickb1912/ipl-complete-dataset-20082020` via `kagglehub`.
- `src/cricket_engine.py`: Builds ball-by-ball 1st-innings state snapshots (`over >= 5`), runs `GroupShuffleSplit` by `match_id`, benchmarks `Ridge` vs `HistGradientBoostingRegressor`, and exports `data/processed/`.
- `app.py`: FastAPI server exposing `/`, `/api/health`, `/api/metrics`, `/api/predict`.
- `templates/index.html`, `static/css/cricket.css`, `static/js/cricket3d.js`, `static/js/cricket.js`: Dark-first Stadium Telemetry UI with Three.js 3D scoring surface and Chart.js trajectory charts.
- `tests/test_cricket.py`: FastAPI TestClient verification.
