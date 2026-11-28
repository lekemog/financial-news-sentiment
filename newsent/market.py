"""Prices and the link between sentiment and returns."""
from __future__ import annotations

import httpx
import numpy as np
import pandas as pd

UA = {"User-Agent": "Mozilla/5.0"}
MARKET_TZ = "America/New_York"


class PriceError(RuntimeError):
    pass


def fetch_prices(ticker: str, range_: str = "3mo", client: httpx.Client | None = None) -> tuple[pd.Series, dict]:
    """Daily closes from Yahoo's public chart endpoint. Returns (closes, meta)."""
    url = f"https://query2.finance.yahoo.com/v8/finance/chart/{ticker}?range={range_}&interval=1d"
    own = client is None
    client = client or httpx.Client(headers=UA, timeout=15)
    try:
        r = client.get(url)
        r.raise_for_status()
        res = r.json()["chart"]["result"]
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise PriceError(f"Price data unavailable for {ticker}: {exc}") from exc
    finally:
        if own:
            client.close()
    if not res:
        raise PriceError(f"Unknown ticker {ticker}.")
    res = res[0]
    ts = pd.to_datetime(res["timestamp"], unit="s", utc=True).tz_convert(MARKET_TZ).normalize().tz_localize(None)
    closes = pd.Series(res["indicators"]["quote"][0]["close"], index=ts, name="close").dropna()
    closes = closes[~closes.index.duplicated(keep="last")]
    return closes, res.get("meta", {})


def assign_sessions(published: pd.Series, sessions: pd.DatetimeIndex) -> pd.Series:
    """Map each timestamp to the trading session whose close it can affect.

    News after the 16:00 ET close (or on a weekend) counts towards the next session.
    """
    local = pd.to_datetime(published, utc=True).dt.tz_convert(MARKET_TZ)
    day = local.dt.normalize().dt.tz_localize(None)
    after_close = local.dt.hour >= 16
    day = day + pd.to_timedelta(after_close.astype(int), unit="D")
    idx = sessions.searchsorted(day.values, side="left")
    mapped = pd.Series(pd.NaT, index=published.index, dtype="datetime64[ns]")
    ok = idx < len(sessions)
    mapped[ok] = sessions[idx[ok]]
    return mapped


def daily_sentiment(df: pd.DataFrame, sessions: pd.DatetimeIndex | None) -> pd.DataFrame:
    """df has columns published, score. Returns per-session mean, count, pos/neg counts."""
    d = df.copy()
    if sessions is not None and len(sessions):
        d["session"] = assign_sessions(d["published"], sessions)
    else:
        d["session"] = pd.to_datetime(d["published"], utc=True).dt.tz_convert(MARKET_TZ).dt.normalize().dt.tz_localize(None)
    d = d.dropna(subset=["session"])
    g = d.groupby("session")
    out = pd.DataFrame({
        "sentiment": g["score"].mean(),
        "count": g["score"].size(),
        "positive": g["label"].apply(lambda s: (s == "positive").sum()),
        "negative": g["label"].apply(lambda s: (s == "negative").sum()),
    })
    return out.sort_index()


def _corr(x: pd.Series, y: pd.Series) -> dict:
    m = pd.concat([x, y], axis=1).dropna()
    n = len(m)
    if n < 5 or m.iloc[:, 0].std() == 0 or m.iloc[:, 1].std() == 0:
        return {"pearson": None, "spearman": None, "n": n}
    r = float(m.iloc[:, 0].corr(m.iloc[:, 1]))
    rho = float(m.iloc[:, 0].rank().corr(m.iloc[:, 1].rank()))  # Spearman without scipy
    t = r * np.sqrt((n - 2) / max(1e-12, 1 - r * r))
    return {"pearson": round(r, 3), "spearman": round(rho, 3), "n": n, "t_stat": round(float(t), 2)}


def link_to_returns(daily: pd.DataFrame, closes: pd.Series) -> dict:
    """Contemporaneous and next-session relationship between sentiment and returns,
    plus a toy long/flat signal (long next session when sentiment > 0)."""
    ret = closes.pct_change().rename("ret")
    j = daily.join(ret, how="right")
    j["next_ret"] = j["ret"].shift(-1)
    same = _corr(j["sentiment"], j["ret"])
    nxt = _corr(j["sentiment"], j["next_ret"])
    sig = j.dropna(subset=["sentiment", "next_ret"])
    long_days = sig[sig["sentiment"] > 0]
    strat = {
        "days_with_news": int(len(sig)),
        "long_days": int(len(long_days)),
        "hit_rate": None if long_days.empty else round(float((long_days["next_ret"] > 0).mean()), 3),
        "avg_next_ret_when_positive": None if long_days.empty else round(float(long_days["next_ret"].mean()), 5),
        "avg_next_ret_when_negative": (
            None if sig[sig["sentiment"] < 0].empty else round(float(sig[sig["sentiment"] < 0]["next_ret"].mean()), 5)
        ),
    }
    return {"same_day": same, "next_day": nxt, "signal": strat}
