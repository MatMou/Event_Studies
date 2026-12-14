"""Construction of the course's main event sample: quarterly earnings
announcements of S&P 100 firms.

The sample is built in one place so that every session uses identical events.
Each step that removes observations is recorded in the ``log`` returned with
the sample, which is the screening table a paper would report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import data, timing


def earnings_sample(start: str = "2021-07-01", end: str = "2025-12-31", winsor: float = 0.01):
    """Quarterly earnings announcements with event-day alignment and surprises.

    Returns
    -------
    events : DataFrame with one row per announcement and columns
        ticker, sector, timestamp (New York time), timing, event_date (tau = 0),
        eps_estimate, eps_reported, price (split-adjusted close two sessions
        before tau = 0), sue (EPS surprise scaled by price, winsorized at
        ``winsor`` in each tail), log_mcap (log market capitalization in USD,
        based on shares outstanding reported before the event).
    log : DataFrame listing each screening step and the remaining count.
    """
    uni = data.load_event_file("sp100_universe")
    # Alphabet has two share classes in the index (GOOGL and GOOG). Keeping
    # both would count every Alphabet release twice with perfectly correlated
    # abnormal returns, so only the class A shares are kept.
    uni = uni[uni["ticker"] != "GOOG"]
    ed = data.load_earnings_dates(uni["ticker"].tolist())
    log = [("Yahoo earnings calendar, S&P 100 firms (one share class per firm)", len(ed))]

    ed = ed[(ed["timestamp"] >= pd.Timestamp(start, tz=timing.NY)) &
            (ed["timestamp"] <= pd.Timestamp(end + " 23:59", tz=timing.NY))]
    log.append((f"announced between {start} and {end}", len(ed)))

    ed = ed.dropna(subset=["eps_reported", "eps_estimate"])
    log.append(("reported EPS and consensus estimate available", len(ed)))

    # keep the first record when Yahoo lists the same release twice
    ed = ed.sort_values(["ticker", "timestamp"])
    gap = ed.groupby("ticker")["timestamp"].diff().dt.days
    ed = ed[(gap.isna()) | (gap > 20)]
    log.append(("duplicate records within 20 days removed", len(ed)))

    cal = data.load_returns("SPY").dropna().index
    al = timing.event_day(ed["timestamp"].to_numpy(), cal)
    ed = ed.reset_index(drop=True)
    ed["event_date"] = al["event_date"].to_numpy()
    ed["timing"] = al["timing"].to_numpy()

    tick = ed["ticker"].unique().tolist()
    close = data.load_prices(tick, "Close")
    pos = pd.Series(np.arange(len(cal)), index=cal)
    price = []
    for t, d in zip(ed["ticker"], ed["event_date"]):
        p = pos.get(d, np.nan)
        price.append(close[t].reindex(cal).iloc[int(p) - 2] if np.isfinite(p) and p >= 2 else np.nan)
    ed["price"] = price
    ed = ed.dropna(subset=["price"])
    log.append(("price two sessions before the event available", len(ed)))

    ed["sue_raw"] = (ed["eps_reported"] - ed["eps_estimate"]) / ed["price"]
    lo, hi = ed["sue_raw"].quantile([winsor, 1 - winsor])
    ed["sue"] = ed["sue_raw"].clip(lo, hi)

    # Market capitalization. Yahoo reports historical share counts as they
    # were at the time, while prices (and EPS) are restated for later splits.
    # The split-adjusted price is therefore multiplied by the product of all
    # split ratios after the event to recover the price actually quoted then.
    sh = data.load_shares_outstanding(tick).sort_values("date")
    sp = data.load_splits(tick)
    mc = []
    for t, d, pr in zip(ed["ticker"], ed["event_date"], ed["price"]):
        s = sh[(sh["ticker"] == t) & (sh["date"] <= d - pd.Timedelta(days=30))]["shares"]
        later = sp[(sp["ticker"] == t) & (sp["date"] > d)]["ratio"]
        factor = float(np.prod(later)) if len(later) else 1.0
        # Yahoo's share counts contain occasional spikes: use the median of the
        # last five reports before the event
        mc.append(np.log(pr * factor * s.tail(5).median()) if len(s) else np.nan)
    ed["log_mcap"] = mc
    # Yahoo's share counts are wrong for a few firms (for example BNY, whose
    # recorded share count is about 3% of the true figure). Market values below
    # USD 5 billion are implausible for S&P 100 members and are set to missing.
    implausible = ed["log_mcap"] < np.log(5e9)
    ed.loc[implausible, "log_mcap"] = np.nan
    log.append((f"market value available and plausible (size set to missing for {int(implausible.sum())} events)",
                int(ed["log_mcap"].notna().sum())))
    ed = ed.merge(uni[["ticker", "sector"]], on="ticker", how="left")
    cols = ["ticker", "sector", "timestamp", "timing", "event_date", "eps_estimate", "eps_reported",
            "price", "sue", "sue_raw", "log_mcap"]
    return ed[cols].reset_index(drop=True), pd.DataFrame(log, columns=["step", "events"])
