"""Mapping announcements to event day zero.

The event day (tau = 0) is the first trading session in which investors can
trade on the news. An announcement released after the close belongs to the
next session; an announcement on a weekend or holiday belongs to the next
session as well. Mapping to the *previous* session (forward-filling the
calendar) is a common bug: it places tau = 0 before the news.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NY = "America/New_York"


def event_day(timestamps, trading_days, close: str = "16:00", tz: str = NY) -> pd.DataFrame:
    """Align announcement times to trading sessions.

    Parameters
    ----------
    timestamps : sequence of timestamps or dates
        Time-zone aware stamps are converted to ``tz``. Naive stamps whose time
        is exactly midnight are treated as "time unknown" and mapped to the
        session of that calendar date (or the next one if the market is shut).
    trading_days : DatetimeIndex
        Sessions of the market in which the security trades (naive dates).
    close : str
        Local closing time; releases at or after it move to the next session.

    Returns
    -------
    DataFrame with columns ``event_date`` (session date) and ``pos`` (integer
    position in ``trading_days``; -1 if beyond the sample) and ``timing``
    ('before_open', 'during', 'after_close' or 'unknown').
    """
    days = pd.DatetimeIndex(trading_days).normalize()
    close_t = pd.Timestamp(close).time()
    open_t = pd.Timestamp("09:30").time()
    out = []
    for ts in pd.Series(timestamps):
        ts = pd.Timestamp(ts)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(tz).tz_localize(None)
            known = True
        else:
            known = ts.time() != pd.Timestamp("00:00").time()
        d = ts.normalize()
        if not known:
            timing = "unknown"
            shift = 0
        elif ts.time() >= close_t:
            timing, shift = "after_close", 1
        elif ts.time() < open_t:
            timing, shift = "before_open", 0
        else:
            timing, shift = "during", 0
        # first session on or after the calendar date, then move one session
        # forward if the release came after the close of that same date
        pos = days.searchsorted(d, side="left")
        is_session = pos < len(days) and days[pos] == d
        if not is_session and timing != "unknown":
            timing = "market_closed"
        if shift and is_session:
            pos += 1
        if pos >= len(days):
            out.append((pd.NaT, -1, timing))
        else:
            out.append((days[pos], int(pos), timing))
    return pd.DataFrame(out, columns=["event_date", "pos", "timing"])


def naive_event_day(dates, trading_days) -> pd.DataFrame:
    """The *incorrect* forward-fill convention, kept for comparison only."""
    days = pd.DatetimeIndex(trading_days).normalize()
    pos = days.get_indexer(pd.DatetimeIndex(pd.to_datetime(dates)).normalize(), method="ffill")
    return pd.DataFrame({"event_date": [days[p] if p >= 0 else pd.NaT for p in pos], "pos": pos})
