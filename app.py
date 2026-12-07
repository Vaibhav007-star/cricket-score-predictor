from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel, Field

from src.cricket_engine import CricketPredictorService

PROJECT_ROOT = Path(__file__).resolve().parent
app = FastAPI(title="Cricket Score Predictor", version="1.0.0")
app.mount("/static", StaticFiles(directory=str(PROJECT_ROOT / "static")), name="static")
templates = Jinja2Templates(directory=str(PROJECT_ROOT / "templates"))

_service: CricketPredictorService | None = None


def get_service() -> CricketPredictorService:
    global _service
    if _service is None:
        _service = CricketPredictorService(PROJECT_ROOT)
    return _service


class PredictRequest(BaseModel):
    batting_team: str
    bowling_team: str
    venue: str
    current_score: int = Field(ge=0, le=350)
    overs_completed: float = Field(ge=5.0, le=19.5)
    wickets_lost: int = Field(ge=0, le=10)
    last_5_runs: int = Field(ge=0, le=180)


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    svc = get_service()
    return templates.TemplateResponse(request, "index.html", {"metrics": svc.metrics})


@app.get("/api/health")
async def health():
    svc = get_service()
    return {
        "status": "ok",
        "matches": svc.metrics["total_matches"],
        "best_model": svc.metrics["best_model"],
        "mae": svc.metrics["mae"],
    }


@app.get("/api/metrics")
async def metrics():
    svc = get_service()
    return JSONResponse(svc.metrics)


@app.post("/api/predict")
async def predict(payload: PredictRequest):
    svc = get_service()
    return svc.predict(
        batting_team=payload.batting_team,
        bowling_team=payload.bowling_team,
        venue=payload.venue,
        current_score=payload.current_score,
        overs_completed=payload.overs_completed,
        wickets_lost=payload.wickets_lost,
        last_5_runs=payload.last_5_runs,
    )
