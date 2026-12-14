"""Long-horizon abnormal returns.

References: Barber and Lyon (1997), Kothari and Warner (1997), Lyon, Barber
and Tsai (1999), Fama (1998), Mitchell and Stafford (2000).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


def long_horizon_returns(events: pd.DataFrame, returns: pd.DataFrame, benchmark: pd.Series,
                         start: int, end: int) -> pd.DataFrame:
    """Buy-and-hold (BHAR) and cumulative (CAR) abnormal returns.

    For each event, the holding period runs from relative day ``start`` to
    ``end`` (inclusive) in the benchmark's calendar. Days on which the stock
    has no return (for example after a delisting) are dropped and reported in
    ``n_days``. BHAR = prod(1+R) - prod(1+R_b); CAR = sum(R - R_b).
    """
    cal = benchmark.dropna().index
    pos = pd.Series(np.arange(len(cal)), index=cal)
    rows = []
    for _, ev in events.iterrows():
        d = pd.Timestamp(ev["event_date"])
        if d not in pos.index or ev["ticker"] not in returns.columns:
            continue
        p = pos[d]
        if p + end >= len(cal):
            continue
        idx = cal[p + start:p + end + 1]
        r = returns[ev["ticker"]].reindex(idx)
        b = benchmark.reindex(idx)
        ok = r.notna()
        rows.append({**ev.to_dict(),
                     "bhr": np.prod(1 + r[ok]) - 1,
                     "bench_bhr": np.prod(1 + b[ok]) - 1,
                     "bhar": np.prod(1 + r[ok]) - np.prod(1 + b[ok]),
                     "car": float((r[ok] - b[ok]).sum()),
                     "n_days": int(ok.sum())})
    return pd.DataFrame(rows)


def skewness_adjusted_t(x) -> float:
    """Skewness-adjusted t statistic of Lyon, Barber and Tsai (1999).

    t_sa = sqrt(n) (S + gamma S^2 / 3 + gamma / (6 n)), with S = mean / sd and
    gamma the sample skewness coefficient sum((x - mean)^3) / (n sd^3).
    """
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    n = len(x)
    sd = x.std(ddof=1)
    S = x.mean() / sd
    g = np.sum((x - x.mean()) ** 3) / (n * sd ** 3)
    return float(np.sqrt(n) * (S + g * S ** 2 / 3 + g / (6 * n)))


def bootstrap_skewness_adjusted(x, n_boot: int = 2000, frac: float = 0.25, seed: int = 0) -> dict:
    """Bootstrapped skewness-adjusted t test (Lyon, Barber and Tsai, 1999).

    Resamples of size n*frac are drawn with replacement. In each resample the
    statistic is computed on observations centred at the full-sample mean, so
    the resampled statistics follow the null distribution. The two-sided
    p-value is twice the smaller tail probability.
    """
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    t_obs = skewness_adjusted_t(x)
    nb = max(int(len(x) * frac), 10)
    tb = np.empty(n_boot)
    for b in range(n_boot):
        s = rng.choice(x, nb, replace=True) - x.mean()
        tb[b] = skewness_adjusted_t(s)
    p = 2 * min(np.mean(tb <= t_obs), np.mean(tb >= t_obs))
    return {"t_sa": t_obs, "p_value": float(min(p, 1.0)), "crit_2.5": float(np.quantile(tb, 0.025)),
            "crit_97.5": float(np.quantile(tb, 0.975)), "n": len(x)}


def calendar_time_portfolio(events: pd.DataFrame, returns: pd.DataFrame, start: int, end: int,
                            calendar: pd.DatetimeIndex, weights: str = "equal",
                            min_firms: int = 1) -> pd.DataFrame:
    """Daily calendar-time portfolio of firms inside their holding window.

    A firm enters the portfolio on relative day ``start`` after its event and
    leaves after relative day ``end``. The portfolio return on each calendar
    day is the equal-weighted mean over the firms held that day. Days with
    fewer than ``min_firms`` holdings are dropped.
    """
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    held = {}
    for _, ev in events.iterrows():
        d = pd.Timestamp(ev["event_date"])
        if d not in pos.index:
            continue
        p = pos[d]
        for q in range(p + start, min(p + end, len(calendar) - 1) + 1):
            held.setdefault(calendar[q], []).append(ev["ticker"])
    rows = []
    for day, tick in sorted(held.items()):
        r = returns.loc[day, tick] if day in returns.index else pd.Series(dtype=float)
        r = pd.Series(r).dropna()
        if len(r) >= min_firms:
            rows.append((day, r.mean(), len(r)))
    return pd.DataFrame(rows, columns=["date", "ret", "n_firms"]).set_index("date")


def factor_regression(excess_ret: pd.Series, factors: pd.DataFrame, cols, hac_lags: int = 5):
    """Time-series regression of portfolio excess returns on factors (HAC SEs)."""
    df = pd.concat([excess_ret.rename("y"), factors[cols]], axis=1, join="inner").dropna()
    X = sm.add_constant(df[cols])
    return sm.OLS(df["y"], X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})
