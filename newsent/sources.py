"""Headline ingestion from free RSS feeds."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import quote_plus

import feedparser
import httpx

UA = {"User-Agent": "Mozilla/5.0 (financial-news-sentiment research tool)"}

# Generic quote/listing pages that show up in news search but carry no news.
_NOISE = re.compile(
    r"stock price,? news|price today|stock quote|quote (?:and|&) history|live price|"
    r"share price & news|stock forecast|price prediction|^\W*\$?[A-Z]{1,5}\W*$",
    re.I,
)


@dataclass
class Headline:
    title: str
    source: str
    published: datetime
    url: str
    feed: str

    def as_dict(self) -> dict:
        return {"title": self.title, "source": self.source, "published": self.published.isoformat(),
                "url": self.url, "feed": self.feed}


def _parse_date(entry) -> datetime | None:
    raw = entry.get("published") or entry.get("updated")
    if not raw:
        return None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _split_source(title: str, fallback: str) -> tuple[str, str]:
    """Google News titles end with ' - Publisher'."""
    m = re.match(r"^(.*\S)\s+-\s+([^-]{2,60})$", title)
    return (m.group(1), m.group(2).strip()) if m else (title, fallback)


def _norm(title: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", title.lower())[:80]


def parse_feed(content: bytes | str, feed_name: str) -> list[Headline]:
    parsed = feedparser.parse(content)
    out = []
    for e in parsed.entries:
        dt = _parse_date(e)
        title = (e.get("title") or "").strip()
        if not dt or not title:
            continue
        src = e.get("source", {}).get("title") if e.get("source") else None
        title, src2 = _split_source(title, src or feed_name)
        out.append(Headline(title, src or src2, dt, e.get("link", ""), feed_name))
    return out


def google_news_url(query: str, days: int | None = None, after: str | None = None, before: str | None = None) -> str:
    q = query
    if after and before:
        q += f" after:{after} before:{before}"
    elif days:
        q += f" when:{days}d"
    return f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-US&gl=US&ceid=US:en"


def google_windows(query: str, days: int, step: int = 7) -> list[tuple[str, str]]:
    """Google News returns at most ~100 items per query, so long look-backs are split
    into weekly windows to keep older days populated."""
    today = datetime.now(timezone.utc).date()
    out = []
    for start in range(0, days, step):
        hi = today - timedelta(days=start - 1)
        lo = today - timedelta(days=min(days, start + step))
        out.append(("Google News", google_news_url(query, after=lo.isoformat(), before=hi.isoformat())))
    return out


def nasdaq_url(ticker: str) -> str:
    return f"https://www.nasdaq.com/feed/rssoutbound?symbol={quote_plus(ticker)}"


def is_relevant(title: str, ticker: str, names: list[str]) -> bool:
    if _NOISE.search(title):
        return False
    t = title.lower()
    keys = [ticker.lower()] + [n.lower() for n in names if len(n) >= 3]
    return any(re.search(rf"\b{re.escape(k)}\b", t) for k in keys)


def company_aliases(long_name: str | None) -> list[str]:
    """'NVIDIA Corporation' -> ['NVIDIA Corporation', 'NVIDIA']"""
    if not long_name:
        return []
    core = re.sub(r",?\s+(inc\.?|corp(oration)?\.?|plc|ltd\.?|limited|holdings?|group|co\.?|company|n\.v\.|s\.a\.|ag|se)$",
                  "", long_name.strip(), flags=re.I)
    first = core.split()[0] if core else ""
    return list(dict.fromkeys([long_name, core, first]))


def fetch_headlines(ticker: str, company: str | None = None, days: int = 30,
                    client: httpx.Client | None = None) -> tuple[list[Headline], list[str]]:
    """Return (deduplicated relevant headlines newest first, list of feed errors)."""
    names = company_aliases(company)
    query = f'"{ticker}" OR "{names[1]}"' if len(names) > 1 else f'"{ticker}" stock'
    feeds = google_windows(query, days) + [("Nasdaq", nasdaq_url(ticker))]
    own = client is None
    client = client or httpx.Client(headers=UA, timeout=15, follow_redirects=True)
    items: list[Headline] = []
    errors = []
    try:
        for name, url in feeds:
            try:
                r = client.get(url)
                r.raise_for_status()
                items += parse_feed(r.content, name)
            except httpx.HTTPError as exc:
                msg = f"{name}: {exc.__class__.__name__}"
                if msg not in errors:
                    errors.append(msg)
    finally:
        if own:
            client.close()

    cutoff = datetime.now(timezone.utc).timestamp() - days * 86400
    seen, out = set(), []
    for h in sorted(items, key=lambda h: h.published, reverse=True):
        key = _norm(h.title)
        if key in seen or h.published.timestamp() < cutoff:
            continue
        if not is_relevant(h.title, ticker, names):
            continue
        seen.add(key)
        out.append(h)
    return out, errors
