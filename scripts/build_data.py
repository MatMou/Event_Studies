"""Download every dataset used in the course into data/cache.

Run once after cloning (about 10 minutes, depending on Yahoo's rate limits):

    python scripts/build_data.py

The notebooks call the same loaders, so running this script is optional; it
only front-loads the downloads and prints a summary of what was retrieved.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from eventstudy import data  # noqa: E402

UNIVERSE = data.load_event_file("sp100_universe")["ticker"].tolist()
CAPSTONE = data.load_event_file("capstone_ai_firms")["ticker"].tolist()
MARKETS = ["SPY", "^GSPC", "^SP500TR", "^N225", "^HSI", "^GDAXI", "^FTSE", "^STOXX50E",
           "TLT", "IEF", "SHY", "LQD", "HYG", "QQQ", "XLK", "XLF", "XLE", "BZ=F"]
FRED = ["DGS3MO", "DGS2", "DGS5", "DGS10", "DGS30", "T10YIE", "DFII10", "VIXCLS",
        "BAMLC0A0CM", "BAMLH0A0HYM2", "BAMLC0A1CAAA", "BAMLC0A4CBBB", "BAMLH0A1HYBB", "BAMLH0A3HYC"]
INTRADAY = ["SPY", "TLT", "QQQ", "UUP"]


def main():
    tickers = sorted(set(UNIVERSE + CAPSTONE + MARKETS))
    px = data.load_prices(tickers)
    have = px.notna().sum()
    print(f"daily prices: {len(tickers)} tickers, {px.index.min().date()} to {px.index.max().date()}")
    missing = have[have == 0].index.tolist()
    if missing:
        print("  no data returned for:", missing)
    ff = data.load_ff_factors()
    print(f"Fama-French factors: {ff.index.min().date()} to {ff.index.max().date()}")
    fr = data.load_fred(FRED)
    print("FRED series:", {c: str(fr[c].dropna().index.min().date()) for c in fr.columns})
    ed = data.load_earnings_dates(UNIVERSE)
    print(f"earnings announcements: {len(ed)} rows for {ed['ticker'].nunique()} firms")
    sh = data.load_shares_outstanding(UNIVERSE)
    print(f"shares outstanding: {len(sh)} rows for {sh['ticker'].nunique()} firms")
    intr = data.load_intraday(INTRADAY)
    print(f"intraday 5-minute bars: {intr.index.min()} to {intr.index.max()}")
    print(f"mpdta: {data.load_mpdta().shape}")


if __name__ == "__main__":
    main()
