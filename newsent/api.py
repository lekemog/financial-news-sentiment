"""HTTP API and static frontend."""
from __future__ import annotations

import re
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .analysis import analyse
from .sentiment import finbert_available, get_scorer

app = FastAPI(title="Financial News Sentiment", version="1.0.0")
WEB = Path(__file__).resolve().parent.parent / "web"
TICKER = re.compile(r"^[A-Za-z0-9.\-^=]{1,12}$")


def _check(ticker: str) -> str:
    if not TICKER.match(ticker):
        raise HTTPException(422, "Ticker should be 1–12 letters, digits, dots or dashes, e.g. AAPL or RY.TO.")
    return ticker.upper()


def _model(model: str) -> str:
    if model not in ("lexicon", "finbert"):
        raise HTTPException(422, "model must be 'lexicon' or 'finbert'.")
    if model == "finbert" and not finbert_available():
        raise HTTPException(400, "FinBERT isn't installed on this server. Install requirements-ml.txt or use the lexicon model.")
    return model


@app.get("/api/health")
def health():
    return {"ok": True, "finbert": finbert_available()}


@app.get("/api/analyse")
def analyse_ticker(ticker: str, model: str = "lexicon", days: int = Query(30, ge=3, le=90)):
    return analyse(_check(ticker), _model(model), days)


@app.get("/api/compare")
def compare(tickers: str = Query(..., description="Comma separated, max 8"), model: str = "lexicon",
            days: int = Query(14, ge=3, le=90)):
    names = [_check(t.strip()) for t in tickers.split(",") if t.strip()][:8]
    model = _model(model)
    out = []
    for t in names:
        r = analyse(t, model, days)
        out.append({"ticker": t, "company": r["company"], **r["summary"],
                    "last_close": r["prices"][-1]["close"] if r["prices"] else None,
                    "period_return": (r["prices"][-1]["close"] / r["prices"][0]["close"] - 1) if len(r["prices"]) > 1 else None})
    return {"model": model, "days": days, "results": out}


class ScoreIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    model: str = "lexicon"


@app.post("/api/score")
def score(body: ScoreIn):
    s = get_scorer(_model(body.model)).score(body.text)
    return {"score": s.score, "label": s.label, "drivers": s.contributions}


if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
