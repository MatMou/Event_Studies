"""Data access with a local cache.

Every dataset used in the course is downloaded from its original public source
on first use and stored in ``data/cache`` (git-ignored). Market data from Yahoo
Finance and ICE BofA indices on FRED cannot be redistributed under their terms
of use, so the repository ships only the download code and the hand-curated
event lists in ``data/events``.

To make results reproducible, every price request is truncated at
``SNAPSHOT_END``. Re-running the notebooks months later therefore uses the same
sample, although Yahoo may occasionally revise historical records.
"""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EVENTS_DIR = DATA_DIR / "events"
CACHE_DIR = DATA_DIR / "cache"

SNAPSHOT_START = "2015-01-01"
SNAPSHOT_END = "2026-12-11"  # last calendar day included in every download

FRENCH_BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}&cosd={start}"


def _cache(name: str) -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return CACHE_DIR / name


def _safe(ticker: str) -> str:
    return ticker.replace("^", "IDX_").replace("=", "_").replace("/", "_")


# ---------------------------------------------------------------------------
# Daily prices (Yahoo Finance)
# ---------------------------------------------------------------------------

def _download_prices(tickers: list[str]) -> None:
    """Download daily OHLCV for tickers missing from the cache, in batches."""
    import yfinance as yf

    todo = [t for t in tickers if not _cache(f"px_{_safe(t)}.csv.gz").exists()]
    end = (pd.Timestamp(SNAPSHOT_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    for i in range(0, len(todo), 20):
        batch = todo[i:i + 20]
        raw = yf.download(batch, start=SNAPSHOT_START, end=end, auto_adjust=False,
                          progress=False, group_by="ticker", threads=True)
        for t in batch:
            try:
                df = raw[t] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                df = pd.DataFrame()
            df = df.dropna(how="all")
            if df.empty:
                # Record the failure so that it is not retried silently.
                pd.DataFrame(columns=["Open", "High", "Low", "Close", "Adj Close", "Volume"]).to_csv(
                    _cache(f"px_{_safe(t)}.csv.gz"))
                continue
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df.index.name = "date"
            df.to_csv(_cache(f"px_{_safe(t)}.csv.gz"))
        time.sleep(1.0)


def load_prices(tickers, field: str = "Adj Close", start: str | None = None,
                end: str | None = None) -> pd.DataFrame:
    """Daily prices for ``tickers`` (one column per ticker).

    ``field='Adj Close'`` is adjusted for splits and dividends (total-return
    price); ``field='Close'`` is adjusted for splits only. Tickers that Yahoo
    no longer serves come back as all-NaN columns.
    """
    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    _download_prices(tickers)
    cols = {}
    for t in tickers:
        df = pd.read_csv(_cache(f"px_{_safe(t)}.csv.gz"), index_col=0, parse_dates=True)
        cols[t] = df[field] if field in df.columns else pd.Series(dtype=float)
    out = pd.DataFrame(cols).sort_index()
    out = out.loc[start or SNAPSHOT_START: end or SNAPSHOT_END]
    out.index.name = "date"
    return out


def load_returns(tickers, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Simple daily total returns computed from dividend-adjusted prices.

    Returns are computed ticker by ticker on each ticker's own trading days,
    so a missing day for one ticker never creates a multi-day return for
    another.
    """
    px = load_prices(tickers, "Adj Close")
    rets = {t: px[t].dropna().pct_change(fill_method=None) for t in px.columns}
    out = pd.DataFrame(rets).sort_index()
    return out.loc[start or SNAPSHOT_START: end or SNAPSHOT_END]


# ---------------------------------------------------------------------------
# Fama-French factors (Kenneth French data library)
# ---------------------------------------------------------------------------

def _french_csv(zip_name: str) -> pd.DataFrame:
    """Parse the first daily table of a Kenneth French CSV zip file."""
    import urllib.request

    with urllib.request.urlopen(FRENCH_BASE + zip_name, timeout=60) as r:
        z = zipfile.ZipFile(io.BytesIO(r.read()))
    text = z.open(z.namelist()[0]).read().decode("latin-1")
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines) if l.strip().split(",")[0].strip().isdigit()) - 1
    body = []
    for l in lines[start + 1:]:
        first = l.split(",")[0].strip()
        if not (first.isdigit() and len(first) == 8):
            break
        body.append(l)
    header = [h.strip() for h in lines[start].split(",")]
    header[0] = "date"
    df = pd.read_csv(io.StringIO("\n".join(body)), header=None, names=header)
    df["date"] = pd.to_datetime(df["date"].astype(str), format="%Y%m%d")
    return df.set_index("date").astype(float) / 100.0


def load_ff_factors() -> pd.DataFrame:
    """Daily Fama-French five factors plus momentum, in decimal units.

    Columns: mkt_rf, smb, hml, rmw, cma, rf, mom, and mkt (= mkt_rf + rf, the
    CRSP value-weighted total market return).
    """
    path = _cache("ff_factors_daily.csv.gz")
    if not path.exists():
        ff5 = _french_csv("F-F_Research_Data_5_Factors_2x3_daily_CSV.zip")
        mom = _french_csv("F-F_Momentum_Factor_daily_CSV.zip")
        ff = ff5.join(mom, how="inner")
        ff.columns = [c.lower().replace("-", "_") for c in ff.columns]
        ff = ff.rename(columns={"mkt_rf": "mkt_rf"})
        ff.to_csv(path)
    ff = pd.read_csv(path, index_col=0, parse_dates=True)
    ff["mkt"] = ff["mkt_rf"] + ff["rf"]
    return ff.loc[SNAPSHOT_START:SNAPSHOT_END]


# ---------------------------------------------------------------------------
# FRED
# ---------------------------------------------------------------------------

def load_fred(series_ids, start: str = "2000-01-01") -> pd.DataFrame:
    """Daily FRED series (levels, as published). Missing days are NaN."""
    import urllib.request

    series_ids = [series_ids] if isinstance(series_ids, str) else list(series_ids)
    out = {}
    for sid in series_ids:
        path = _cache(f"fred_{sid}.csv")
        if not path.exists():
            url = FRED_CSV.format(sid=sid, start=start)
            with urllib.request.urlopen(url, timeout=60) as r:
                path.write_bytes(r.read())
        s = pd.read_csv(path, index_col=0, parse_dates=True).iloc[:, 0]
        out[sid] = pd.to_numeric(s, errors="coerce")
    df = pd.DataFrame(out)
    df.index.name = "date"
    return df.loc[:SNAPSHOT_END]


# ---------------------------------------------------------------------------
# Earnings announcements (Yahoo Finance)
# ---------------------------------------------------------------------------

def load_earnings_dates(tickers, limit: int = 60) -> pd.DataFrame:
    """Earnings announcements with time stamps and analyst EPS consensus.

    Columns: ticker, timestamp (America/New_York), eps_estimate, eps_reported,
    surprise_pct. Yahoo stamps after-close releases at 16:00 and
    before-open releases between 06:00 and 09:00.
    """
    import yfinance as yf

    path = _cache("earnings_dates.csv")
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["ticker"])
    todo = [t for t in tickers if t not in set(have["ticker"])]
    rows = [have] if len(have) else []
    for t in todo:
        try:
            ed = yf.Ticker(t).get_earnings_dates(limit=limit)
        except Exception:
            ed = None
        if ed is None or len(ed) == 0:
            rows.append(pd.DataFrame({"ticker": [t], "timestamp": [np.nan]}))
            continue
        ed = ed.reset_index()
        ed.columns = ["timestamp", "eps_estimate", "eps_reported", "surprise_pct"][: len(ed.columns)]
        ed["timestamp"] = ed["timestamp"].astype(str)
        ed.insert(0, "ticker", t)
        rows.append(ed)
        time.sleep(0.5)
    allrows = pd.concat(rows, ignore_index=True)
    allrows.to_csv(path, index=False)
    out = allrows[allrows["ticker"].isin(tickers)].dropna(subset=["timestamp"]).copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True).dt.tz_convert("America/New_York")
    out = out[out["timestamp"] <= pd.Timestamp(SNAPSHOT_END, tz="America/New_York")]
    return out.sort_values(["ticker", "timestamp"]).reset_index(drop=True)


def load_shares_outstanding(tickers) -> pd.DataFrame:
    """Shares outstanding history (long format: ticker, date, shares)."""
    import yfinance as yf

    path = _cache("shares_outstanding.csv")
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["ticker", "date", "shares"])
    todo = [t for t in tickers if t not in set(have["ticker"])]
    rows = [have] if len(have) else []
    for t in todo:
        try:
            s = yf.Ticker(t).get_shares_full(start="2014-01-01", end=SNAPSHOT_END)
        except Exception:
            s = None
        if s is None or len(s) == 0:
            rows.append(pd.DataFrame({"ticker": [t], "date": [np.nan], "shares": [np.nan]}))
            continue
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        rows.append(pd.DataFrame({"ticker": t, "date": s.index.strftime("%Y-%m-%d"), "shares": s.values}))
        time.sleep(0.5)
    allrows = pd.concat(rows, ignore_index=True)
    allrows.to_csv(path, index=False)
    out = allrows[allrows["ticker"].isin(tickers)].dropna().copy()
    out["date"] = pd.to_datetime(out["date"])
    return out


def load_splits(tickers) -> pd.DataFrame:
    """Stock split history (long format: ticker, date, ratio)."""
    import yfinance as yf

    path = _cache("splits.csv")
    have = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["ticker", "date", "ratio"])
    todo = [t for t in tickers if t not in set(have["ticker"])]
    rows = [have] if len(have) else []
    for t in todo:
        try:
            s = yf.Ticker(t).splits
        except Exception:
            s = pd.Series(dtype=float)
        if len(s) == 0:
            rows.append(pd.DataFrame({"ticker": [t], "date": [np.nan], "ratio": [np.nan]}))
            continue
        s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
        rows.append(pd.DataFrame({"ticker": t, "date": s.index.strftime("%Y-%m-%d"), "ratio": s.values}))
    allrows = pd.concat(rows, ignore_index=True)
    allrows.to_csv(path, index=False)
    out = allrows[allrows["ticker"].isin(tickers)].dropna().copy()
    out["date"] = pd.to_datetime(out["date"])
    return out


# ---------------------------------------------------------------------------
# Intraday prices (Yahoo keeps 5-minute bars for about 60 days only)
# ---------------------------------------------------------------------------

def load_intraday(tickers, interval: str = "5m") -> pd.DataFrame:
    """Intraday close prices in New York time.

    Yahoo only serves the last 60 days of 5-minute bars, so the first download
    is frozen in the cache. A fresh clone run later will retrieve a different
    window; the notebook that uses these data checks for this.
    """
    import yfinance as yf

    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    path = _cache(f"intraday_{interval}.csv.gz")
    if not path.exists():
        raw = yf.download(tickers, period="60d", interval=interval, auto_adjust=True,
                          progress=False, group_by="ticker")
        frames = {t: raw[t]["Close"] for t in tickers}
        df = pd.DataFrame(frames)
        df.index = pd.to_datetime(df.index).tz_convert("America/New_York")
        df.to_csv(path)
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True).tz_convert("America/New_York")
    return df[[t for t in tickers if t in df.columns]]


# ---------------------------------------------------------------------------
# Hand-curated event lists and teaching datasets
# ---------------------------------------------------------------------------

def load_event_file(name: str) -> pd.DataFrame:
    """Read a committed event list from ``data/events/<name>.csv``."""
    return pd.read_csv(EVENTS_DIR / f"{name}.csv", comment="#")


def load_mpdta() -> pd.DataFrame:
    """County teen employment panel used by Callaway and Sant'Anna (2021).

    Downloaded from the ``did`` R package repository (bcallaway11/did).
    Columns: year, countyreal, lpop, lemp, first.treat, treat.
    """
    import urllib.request

    path = _cache("mpdta.csv")
    if not path.exists():
        import pyreadr

        url = "https://raw.githubusercontent.com/bcallaway11/did/master/data/mpdta.rda"
        tmp = _cache("mpdta.rda")
        with urllib.request.urlopen(url, timeout=60) as r:
            tmp.write_bytes(r.read())
        df = pyreadr.read_r(str(tmp))["mpdta"]
        df.to_csv(path, index=False)
    return pd.read_csv(path)
