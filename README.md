# financial-news-sentiment

AI-powered financial news and market sentiment analysis.

Type a ticker and the app pulls the last 7–60 days of headlines, scores each one with a finance-tuned model, rolls them up into a daily sentiment series aligned to trading sessions, and tests whether that sentiment actually lines up with the stock's returns.

![News Sentiment screenshot](docs/screenshot.png)

## Project authors

This project is a joint collaboration by:

- **Leke Mogaji** ([@lekemog](https://github.com/lekemog))
- **Alpha Matuluko** ([@matulukoalpha](https://github.com/matulukoalpha))

Both are credited as co-developers of the project.

## What it does

- **Ingests news from free RSS feeds**: Google News (split into weekly windows to get past its ~100-item cap) and Nasdaq. Headlines are de-duplicated across syndicated copies, and quote pages and articles that don't mention the company are filtered out.
- **Two sentiment models, same interface**
  - **Finance lexicon** (default): VADER re-tuned for markets. Out of the box VADER doesn't know that *beat*, *upgrade* or *buyback* are good news, or that *downgrade* or *guidance cut* are bad, and it rates *share* and *interest* as positive. A Loughran-McDonald-style overlay plus phrase rules ("misses estimates", "raises full-year guidance", "52-week low") fixes that. Every score comes with the words that drove it.
  - **FinBERT** (optional): the `ProsusAI/finbert` transformer. Score = P(positive) − P(negative).
- **Aligns news to trading sessions**: headlines published after the 16:00 New York close, or on weekends, count towards the next session, so a story can't "predict" a move that already happened.
- **Tests the link to price**: same-day and next-day Pearson and Spearman correlations with t-stats, plus a toy long-after-positive-days signal (hit rate and average next-day return).
- **Compare view** ranks up to 8 tickers by sentiment next to their price change.

## Run it

```bash
pip install -r requirements.txt          # add requirements-ml.txt for FinBERT
uvicorn newsent.api:app --reload
# open http://localhost:8000  (try the offline ticker DEMO if you have no network)
```

Command line:

```bash
python -m newsent NVDA --days 30
python -m newsent AAPL --model finbert
```

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/analyse?ticker=NVDA&days=30&model=lexicon` | Headlines with scores, daily series, prices, statistics |
| `GET` | `/api/compare?tickers=NVDA,AMD&days=14` | Summary per ticker |
| `POST` | `/api/score` | `{"text": "...", "model": "lexicon"}` → score, label, drivers |

Results are cached for 10 minutes. Interactive docs at `/docs`.

## Project layout

```
newsent/
  sources.py     RSS fetching, parsing, de-duplication, relevance filter
  sentiment.py   finance lexicon + phrase rules, FinBERT wrapper
  market.py      Yahoo prices, session alignment, correlation and signal tests
  analysis.py    end-to-end pipeline, caching, offline DEMO dataset
  api.py         FastAPI app, serves the frontend
web/             frontend (vanilla JS + Chart.js)
tests/           pytest suite, no network needed
```

## Caveats

- Headlines aren't article bodies, and 20–40 sessions is a small sample. Treat the statistics as exploratory, not as a trading signal.
- Free feeds and Yahoo's chart endpoint can rate-limit; the app reports which source failed instead of silently returning less data.
- Headline text belongs to the publishers; the app links back to the original articles.
