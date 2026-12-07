# Cricket Score Predictor

IPL / T20 First-Innings Score Predictor trained on real ball-by-ball Kaggle IPL data (`patrickb1912/ipl-complete-dataset-20082020`), using `GroupShuffleSplit` by `match_id` to guarantee zero intra-match leakage, paired with a Stadium Telemetry UI and Three.js 3D Scoring Surface.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/fetch_data.py
python -m src.cricket_engine
uvicorn app:app --host 127.0.0.1 --port 8024
```

## Verification
```bash
python -m pytest -v
```
