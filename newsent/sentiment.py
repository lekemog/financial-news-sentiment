"""Headline sentiment scorers.

Two interchangeable scorers, both returning a score in [-1, 1]:

* ``LexiconScorer``: VADER re-tuned for finance. General-purpose VADER
  misreads market language ("shares *fall* short" is fine, but "beat",
  "downgrade", "guidance cut" are unknown or wrong), so we overlay a
  finance lexicon in the spirit of Loughran-McDonald plus phrase rules.
  Fast, dependency-light and explainable: it reports which words moved
  the score.
* ``FinBertScorer``: ProsusAI/finbert transformer (optional, needs
  ``transformers`` + ``torch``). Score = P(positive) - P(negative).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

# Valence on VADER's -4..+4 scale.
FINANCE_LEXICON: dict[str, float] = {
    # positive
    "beat": 2.2, "beats": 2.2, "outperform": 2.0, "outperforms": 2.0, "outperformed": 2.0,
    "upgrade": 2.3, "upgrades": 2.3, "upgraded": 2.3, "bullish": 2.5, "rally": 2.0, "rallies": 2.0,
    "rallied": 2.0, "surge": 2.3, "surges": 2.3, "surged": 2.3, "soar": 2.5, "soars": 2.5,
    "soared": 2.5, "jump": 1.6, "jumps": 1.6, "jumped": 1.6, "climb": 1.3, "climbs": 1.3,
    "gain": 1.4, "gains": 1.4, "rebound": 1.6, "rebounds": 1.6, "record": 1.2, "profit": 1.3,
    "profitable": 1.6, "dividend": 0.8, "buyback": 1.5, "buybacks": 1.5, "overweight": 1.5,
    "accretive": 1.6, "tailwind": 1.5, "tailwinds": 1.5, "breakout": 1.6, "expands": 0.9,
    "approval": 1.6, "approved": 1.5, "wins": 1.6, "secures": 1.4, "raises": 0.8, "hike": 0.3,
    # negative
    "miss": -2.2, "misses": -2.2, "missed": -2.2, "downgrade": -2.4, "downgrades": -2.4,
    "downgraded": -2.4, "underperform": -2.0, "underweight": -1.5, "bearish": -2.5,
    "plunge": -2.8, "plunges": -2.8, "plunged": -2.8, "tumble": -2.4, "tumbles": -2.4,
    "tumbled": -2.4, "slump": -2.2, "slumps": -2.2, "sink": -2.0, "sinks": -2.0, "sank": -2.0,
    "slide": -1.6, "slides": -1.6, "fall": -1.5, "falls": -1.5, "fell": -1.5, "drop": -1.5,
    "drops": -1.5, "dropped": -1.5, "decline": -1.4, "declines": -1.4, "sell-off": -2.2,
    "selloff": -2.2, "lawsuit": -2.0, "sued": -2.0, "probe": -1.8, "investigation": -1.6,
    "fraud": -3.2, "bankruptcy": -3.4, "default": -2.6, "layoffs": -2.0, "layoff": -2.0,
    "cuts": -1.2, "recall": -1.8, "headwind": -1.5, "headwinds": -1.5, "warning": -1.8,
    "warns": -1.8, "dilution": -1.8, "dilutive": -1.8, "volatile": -1.0, "volatility": -0.8,
    "resigns": -1.4, "resignation": -1.4, "short": -0.6, "fine": -0.6, "fined": -2.0,
    "tariff": -1.0, "tariffs": -1.0, "recession": -2.2, "delisted": -2.8, "halted": -1.8,
    # VADER words that are neutral in finance
    "share": 0.0, "shares": 0.0, "stock": 0.0, "interest": 0.0, "liability": -0.4,
    "crude": 0.0, "safety": 0.0, "security": 0.0, "securities": 0.0, "playing": 0.0, "support": 0.6,
    "value": 0.4, "growth": 0.8, "bull": 1.5, "bear": -1.5, "high": 0.0, "low": 0.0, "top": 0.0,
}

# Multi-word phrases are rewritten into a single token VADER can score.
PHRASES: list[tuple[str, str, float]] = [
    (r"\bbeats? (?:analyst |wall street |street )?(?:estimates|expectations|forecasts)\b", "phr_beat_est", 2.8),
    (r"\bmiss(?:es|ed)? (?:analyst |wall street |street )?(?:estimates|expectations|forecasts)\b", "phr_miss_est", -2.8),
    (r"\b(?:raises|raised|lifts|boosts) (?:its |full[- ]year |annual )?(?:guidance|outlook|forecast)\b", "phr_raise_guid", 2.8),
    (r"\b(?:cuts|cut|lowers|lowered|slashes) (?:its |full[- ]year |annual )?(?:guidance|outlook|forecast)\b", "phr_cut_guid", -2.8),
    (r"\ball[- ]time high\b|\brecord high\b", "phr_record_high", 2.2),
    (r"\b52[- ]week low\b|\bmulti[- ]year low\b", "phr_new_low", -2.0),
    (r"\bprice target (?:raised|hike|increase)\b|\braises price target\b", "phr_pt_up", 1.8),
    (r"\bprice target (?:cut|lowered)\b|\b(?:cuts|lowers) price target\b", "phr_pt_down", -1.8),
    (r"\bshort seller\b|\bshort report\b", "phr_short_report", -2.2),
    (r"\bfalls? short\b", "phr_fall_short", -2.0),
]


PHRASE_LABELS = {
    "phr_beat_est": "beats estimates", "phr_miss_est": "misses estimates",
    "phr_raise_guid": "raises guidance", "phr_cut_guid": "cuts guidance",
    "phr_record_high": "record high", "phr_new_low": "52-week low",
    "phr_pt_up": "price target raised", "phr_pt_down": "price target cut",
    "phr_short_report": "short-seller report", "phr_fall_short": "falls short",
}


@dataclass
class Score:
    score: float                      # -1..1
    label: str                        # positive / negative / neutral
    contributions: list[tuple[str, float]] = field(default_factory=list)


def label_for(score: float, band: float = 0.05) -> str:
    return "positive" if score >= band else "negative" if score <= -band else "neutral"


class LexiconScorer:
    name = "lexicon"

    def __init__(self) -> None:
        self._vader = SentimentIntensityAnalyzer()
        self._vader.lexicon.update(FINANCE_LEXICON)
        for _, token, val in PHRASES:
            self._vader.lexicon[token] = val
        self._phrases = [(re.compile(p, re.I), tok) for p, tok, _ in PHRASES]

    def _rewrite(self, text: str) -> str:
        for rx, tok in self._phrases:
            text = rx.sub(f" {tok} ", text)
        return text

    def score(self, text: str) -> Score:
        t = self._rewrite(text)
        s = self._vader.polarity_scores(t)["compound"]
        contrib = []
        for w in re.findall(r"[a-z_\-']+", t.lower()):
            v = self._vader.lexicon.get(w)
            if v:
                contrib.append((PHRASE_LABELS.get(w, w), round(v, 2)))
        return Score(round(s, 4), label_for(s), contrib)

    def score_many(self, texts: list[str]) -> list[Score]:
        return [self.score(t) for t in texts]


class FinBertScorer:
    name = "finbert"

    def __init__(self, model: str = "ProsusAI/finbert") -> None:
        try:
            from transformers import pipeline  # noqa: WPS433 - optional dependency
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("FinBERT needs `pip install -r requirements-ml.txt`.") from exc
        self._pipe = pipeline("text-classification", model=model, top_k=None, truncation=True)

    def score_many(self, texts: list[str]) -> list[Score]:
        out = []
        for probs in self._pipe(list(texts), batch_size=16):
            p = {d["label"].lower(): d["score"] for d in probs}
            s = p.get("positive", 0) - p.get("negative", 0)
            out.append(Score(round(s, 4), label_for(s, 0.15)))
        return out

    def score(self, text: str) -> Score:
        return self.score_many([text])[0]


@lru_cache(maxsize=2)
def get_scorer(name: str = "lexicon"):
    if name == "finbert":
        return FinBertScorer()
    if name == "lexicon":
        return LexiconScorer()
    raise ValueError(f"Unknown model '{name}'. Use 'lexicon' or 'finbert'.")


def finbert_available() -> bool:
    try:
        import transformers  # noqa: F401
        import torch  # noqa: F401
    except ImportError:
        return False
    return True
