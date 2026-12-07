from __future__ import annotations

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)


def test_health_and_metrics():
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "ok"
    assert data["matches"] > 400

    mres = client.get("/api/metrics")
    assert mres.status_code == 200
    mdata = mres.json()
    assert len(mdata["teams"]) >= 6
    assert len(mdata["venues"]) >= 10
    assert len(mdata["surface_3d"]) > 50


def test_score_prediction():
    mdata = client.get("/api/metrics").json()
    res = client.post(
        "/api/predict",
        json={
            "batting_team": mdata["teams"][0],
            "bowling_team": mdata["teams"][1],
            "venue": mdata["venues"][0],
            "current_score": 98,
            "overs_completed": 11.2,
            "wickets_lost": 2,
            "last_5_runs": 46,
        },
    )
    assert res.status_code == 200
    pdata = res.json()
    assert pdata["predicted_score"] >= 98
    assert pdata["band_low"] <= pdata["predicted_score"] <= pdata["band_high"]
    assert len(pdata["trajectory"]) >= 8
