"""End-to-end pipeline: headlines -> scores -> daily series -> link to price."""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone

import httpx
import numpy as np
import pandas as pd

from .market import PriceError, daily_sentiment, fetch_prices, link_to_returns
from .sentiment import get_scorer
from .sources import UA, Headline, fetch_headlines

_CACHE: dict[tuple, tuple[float, dict]] = {}
TTL = 600


def analyse(ticker: str, model: str = "lexicon", days: int = 30, use_cache: bool = True) -> dict:
    ticker = ticker.strip().upper()
    key = (ticker, model, days)
    if use_cache and key in _CACHE and time.time() - _CACHE[key][0] < TTL:
        return _CACHE[key][1]

    if ticker == "DEMO":
        headlines, closes, meta, errors = demo_data(days)
    else:
        with httpx.Client(headers=UA, timeout=15, follow_redirects=True) as client:
            errors = []
            try:
                closes, meta = fetch_prices(ticker, "3mo" if days <= 60 else "6mo", client)
            except PriceError as exc:
                closes, meta = None, {}
                errors.append(str(exc))
            company = meta.get("longName") or meta.get("shortName")
            headlines, feed_errors = fetch_headlines(ticker, company, days, client)
            errors += feed_errors
    result = build(ticker, headlines, closes, meta, model, days)
    result["warnings"] = errors
    _CACHE[key] = (time.time(), result)
    return result


def build(ticker: str, headlines: list[Headline], closes: pd.Series | None, meta: dict, model: str, days: int) -> dict:
    scorer = get_scorer(model)
    scores = scorer.score_many([h.title for h in headlines]) if headlines else []
    rows = []
    for h, s in zip(headlines, scores):
        d = h.as_dict()
        d.update(score=s.score, label=s.label, drivers=s.contributions)
        rows.append(d)

    out: dict = {
        "ticker": ticker,
        "company": meta.get("longName") or meta.get("shortName") or ticker,
        "currency": meta.get("currency"),
        "model": scorer.name,
        "days": days,
        "headlines": rows,
        "summary": summarise(rows),
        "daily": [],
        "prices": [],
        "stats": None,
    }
    if not rows:
        return out

    df = pd.DataFrame(rows)
    sessions = closes.index if closes is not None and len(closes) else None
    daily = daily_sentiment(df, sessions)
    if closes is not None and len(closes):
        start = pd.Timestamp(datetime.now(timezone.utc) - timedelta(days=days)).tz_localize(None).normalize()
        window = closes[closes.index >= start - pd.Timedelta(days=3)]
        out["prices"] = [{"date": d.strftime("%Y-%m-%d"), "close": round(float(c), 4)} for d, c in window.items()]
        out["stats"] = link_to_returns(daily, window)
    out["daily"] = [
        {"date": d.strftime("%Y-%m-%d"), "sentiment": round(float(r.sentiment), 4), "count": int(r["count"]),
         "positive": int(r.positive), "negative": int(r.negative)}
        for d, r in daily.iterrows()
    ]
    return out


def summarise(rows: list[dict]) -> dict:
    if not rows:
        return {"count": 0, "mean": None, "positive": 0, "negative": 0, "neutral": 0, "recent_mean": None, "trend": None}
    s = np.array([r["score"] for r in rows])
    labels = [r["label"] for r in rows]
    t = pd.to_datetime([r["published"] for r in rows], utc=True)
    newest = t.max()
    recent = s[t >= newest - pd.Timedelta(days=7)]
    older = s[t < newest - pd.Timedelta(days=7)]
    return {
        "count": len(rows),
        "mean": round(float(s.mean()), 4),
        "positive": labels.count("positive"),
        "negative": labels.count("negative"),
        "neutral": labels.count("neutral"),
        "recent_mean": round(float(recent.mean()), 4) if len(recent) else None,
        "trend": round(float(recent.mean() - older.mean()), 4) if len(recent) and len(older) else None,
    }


# ---------------------------------------------------------------------------
# Offline demo: clearly synthetic company and headlines, for trying the UI
# without network access and for tests.
_DEMO = [
    ("Demo Robotics beats estimates as warehouse orders surge", 0),
    ("Analyst upgrades Demo Robotics to overweight, raises price target", 1),
    ("Demo Robotics shares slide after supplier warns on chip shortage", 3),
    ("Demo Robotics announces $2bn buyback programme", 5),
    ("Regulator opens probe into Demo Robotics safety reporting", 7),
    ("Demo Robotics CFO to present at industry conference", 8),
    ("Demo Robotics misses revenue expectations, cuts full-year guidance", 11),
    ("Demo Robotics stock tumbles to 52-week low", 12),
    ("Short seller report targets Demo Robotics accounting", 13),
    ("Demo Robotics rebounds as company rejects short report claims", 15),
    ("Demo Robotics wins defence contract worth $400m", 18),
    ("Demo Robotics hits record high on AI automation optimism", 21),
    ("Demo Robotics announces layoffs in European unit", 24),
    ("Demo Robotics declares quarterly dividend", 26),
    ("Demo Robotics rallies after strong delivery numbers", 28),
]


def demo_data(days: int = 30):
    now = datetime.now(timezone.utc).replace(hour=14, minute=0, second=0, microsecond=0)
    heads = [Headline(t, "Demo Wire (synthetic)", now - timedelta(days=d, hours=i % 5), "", "Demo")
             for i, (t, d) in enumerate(_DEMO) if d <= days]
    sessions = pd.bdate_range(end=pd.Timestamp(now.date()), periods=max(days, 30) + 5)
    rng = np.random.default_rng(3)
    closes = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0005, 0.018, len(sessions)))), index=sessions)
    return heads, closes, {"longName": "Demo Robotics (synthetic)", "currency": "USD"}, []
