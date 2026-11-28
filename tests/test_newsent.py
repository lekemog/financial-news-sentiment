from pathlib import Path

import pandas as pd

from newsent.analysis import build, demo_data, summarise
from newsent.market import assign_sessions, link_to_returns
from newsent.sentiment import LexiconScorer
from newsent.sources import company_aliases, is_relevant, parse_feed

FIX = Path(__file__).parent / "fixtures"
lex = LexiconScorer()


def test_finance_phrases_flip_vader_defaults():
    assert lex.score("Acme beats estimates").label == "positive"
    assert lex.score("Acme misses estimates").label == "negative"
    assert lex.score("Acme cuts full-year guidance").score < -0.4
    assert lex.score("Analyst downgrades Acme").label == "negative"
    # 'share' and 'interest' are neutral in finance even though VADER rates them positive
    assert lex.score("Acme share interest").label == "neutral"


def test_contributions_explain_score():
    s = lex.score("Acme raises guidance after record high")
    words = [w for w, _ in s.contributions]
    assert "raises guidance" in words and "record high" in words


def test_parse_feed_splits_publisher_and_dates():
    items = parse_feed((FIX / "google.xml").read_bytes(), "Google News")
    assert items[0].title == "Acme Corp beats estimates and raises full-year guidance"
    assert items[0].source == "Example Wire"
    assert items[0].published.tzinfo is not None


def test_relevance_filter_drops_quote_pages_and_other_companies():
    names = company_aliases("Acme Corp")
    assert names[-1] == "Acme"
    assert is_relevant("ACME shares plunge after accounting probe", "ACME", names)
    assert not is_relevant("Acme Corp (ACME) stock price, news, quote and history", "ACME", names)
    assert not is_relevant("Unrelated company announces dividend", "ACME", names)


def test_after_close_news_maps_to_next_session():
    sessions = pd.DatetimeIndex(["2026-11-02", "2026-11-03", "2026-11-04"])
    pub = pd.Series(["2026-11-02T15:00:00Z",   # 10:00 ET -> same day
                     "2026-11-03T22:30:00Z"])  # 17:30 ET -> next session
    m = assign_sessions(pub, sessions)
    assert list(m.dt.strftime("%Y-%m-%d")) == ["2026-11-02", "2026-11-04"]


def test_link_to_returns_detects_perfect_relationship():
    idx = pd.bdate_range("2026-01-01", periods=30)
    sent = pd.Series([0.5, -0.5] * 15, index=idx)
    rets = sent.shift(1).fillna(0) * 0.02          # tomorrow's return follows today's sentiment
    closes = 100 * (1 + rets).cumprod()
    daily = pd.DataFrame({"sentiment": sent})
    st = link_to_returns(daily, closes)
    assert st["next_day"]["pearson"] > 0.99
    assert st["signal"]["hit_rate"] == 1.0


def test_build_on_demo_data_end_to_end():
    heads, closes, meta, _ = demo_data(30)
    r = build("DEMO", heads, closes, meta, "lexicon", 30)
    assert r["summary"]["count"] == len(heads)
    assert r["daily"] and r["prices"] and r["stats"] is not None
    assert summarise([])["count"] == 0


def test_api_score_and_demo():
    from fastapi.testclient import TestClient
    from newsent.api import app
    c = TestClient(app)
    assert c.post("/api/score", json={"text": "Acme beats estimates"}).json()["label"] == "positive"
    assert c.get("/api/analyse", params={"ticker": "DEMO"}).status_code == 200
    assert c.get("/api/analyse", params={"ticker": "bad ticker!"}).status_code == 422
