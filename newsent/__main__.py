"""python -m newsent NVDA [--model finbert] [--days 30]"""
import argparse

from .analysis import analyse


def main() -> None:
    p = argparse.ArgumentParser(description="Score recent news sentiment for a ticker.")
    p.add_argument("ticker")
    p.add_argument("--model", default="lexicon", choices=["lexicon", "finbert"])
    p.add_argument("--days", type=int, default=30)
    p.add_argument("-n", type=int, default=15, help="Headlines to print")
    a = p.parse_args()
    r = analyse(a.ticker, a.model, a.days, use_cache=False)
    s = r["summary"]
    print(f"{r['company']} ({r['ticker']}) · {s['count']} headlines · model={r['model']}")
    if s["count"]:
        print(f"Mean sentiment {s['mean']:+.3f}  |  +{s['positive']} / ={s['neutral']} / -{s['negative']}")
    for h in r["headlines"][: a.n]:
        print(f"{h['score']:+.2f}  {h['published'][:10]}  {h['title'][:90]}  ({h['source']})")
    st = r.get("stats")
    if st:
        print(f"\nSame-day corr: {st['same_day']}\nNext-day corr: {st['next_day']}\nSignal: {st['signal']}")
    for w in r["warnings"]:
        print("warning:", w)


if __name__ == "__main__":
    main()
