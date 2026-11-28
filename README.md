# Financial News Sentiment Analyser

**Financial natural language processing and exploratory market signal research.**

Developed collaboratively by [Leke Mogaji](https://github.com/lekemog), [Alpha Matuluko](https://github.com/matulukoalpha) and Ambrose.

We started this project with a simple research question: does the tone of financial news contain useful information about subsequent stock returns?

Rather than just labelling headlines as positive or negative, we wanted to build a pipeline that connects sentiment to market data and allows us to test that relationship quantitatively.

![Financial News Sentiment dashboard](docs/screenshot.png)

## Research pipeline

| Stage | Approach |
| --- | --- |
| News collection | Google News and Nasdaq RSS feeds, covering 7–60 days. |
| Cleaning | Remove syndicated duplicates, quote pages and irrelevant headlines. |
| Sentiment scoring | Compare a finance-adjusted VADER lexicon with optional FinBERT inference. |
| Market alignment | Assign headlines to trading sessions and combine them into daily sentiment scores. |
| Evaluation | Examine Pearson and Spearman correlations, t-statistics and an exploratory next-day trading rule. |

Google News requests are split into weekly windows to work around feed size limits. The comparison view supports up to eight tickers.

### Sentiment models

General-purpose sentiment models do not always interpret financial terminology correctly. For example, an earnings beat or a guidance cut carries a specific meaning that a generic dictionary may miss.

Our default model adjusts VADER with finance-specific vocabulary and phrase rules, drawing on the approach of financial sentiment dictionaries such as Loughran–McDonald. It also exposes the words contributing to each score.

The optional transformer model uses [FinBERT](https://huggingface.co/ProsusAI/finbert), with sentiment calculated as:

**Sentiment = P(positive) − P(negative)**

### Market alignment and evaluation

Timing matters when testing a potential trading signal. We assign headlines published after the 16:00 New York market close or on weekends to the following trading session. This reduces one source of look-ahead bias.

We examine same-day and next-day return correlations separately. We also evaluate a simple long-after-positive-days rule using its hit rate and average next-day return. Same-day correlation is descriptive, not evidence that a tradable forecast was available before the move.

## Getting started

```bash
git clone https://github.com/lekemog/financial-news-sentiment.git
cd financial-news-sentiment
pip install -r requirements.txt
uvicorn newsent.api:app --reload
```

Open [localhost:8000](http://localhost:8000) and enter a ticker. Use `DEMO` for offline exploration. To enable FinBERT, install the optional dependencies with `pip install -r requirements-ml.txt`.

### Command line

```bash
python -m newsent NVDA --days 30
python -m newsent AAPL --model finbert
```

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/api/analyse?ticker=NVDA&days=30&model=lexicon` | Headlines, scores, market data and statistics. |
| GET | `/api/compare?tickers=NVDA,AMD&days=14` | Compare sentiment across tickers. |
| POST | `/api/score` | Score text using the selected model. |

Example score request: `{"text": "Company raises full-year guidance", "model": "lexicon"}`.

Results are cached for ten minutes. Interactive documentation is at `/docs`.

## Repository structure

```text
newsent/
  sources.py     RSS ingestion and relevance filtering
  sentiment.py   Lexicon and FinBERT models
  market.py      Market data, session alignment and statistics
  analysis.py    Analysis pipeline and caching
  api.py         FastAPI backend
web/             Dashboard (JavaScript and Chart.js)
tests/           Offline pytest suite
```

## Limitations and next steps

Headline sentiment is not the same as article-level sentiment, and a sample of 20–40 trading sessions is too small to establish a reliable trading edge. Free data feeds and Yahoo's chart endpoint can also be rate-limited; source failures are surfaced in the application.

We would like to extend the analysis to longer historical periods, compare performance around earnings announcements and test signals out of sample with transaction costs and explicit execution assumptions.

This is an exploratory research project, not a validated trading strategy. News remains the property of its original publishers.
