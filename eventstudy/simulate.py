"""Brown-Warner style simulations of the size and power of event-study tests.

Pseudo-events are drawn at random from a panel of actual daily returns, so
the simulated abnormal returns inherit the fat tails, volatility clustering
and cross-correlation of real data (Brown and Warner, 1985). The true effect
of a pseudo-event is zero unless one is added.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import inference as inf
from .models import fit_predict


def prepare_panel(returns: pd.DataFrame, market: pd.Series):
    """Align returns and market on the market's calendar as NumPy arrays."""
    cal = market.dropna().index
    Y = returns.reindex(cal).to_numpy(float)
    m = market.reindex(cal).to_numpy(float)
    return {"cal": cal, "Y": Y, "m": m, "tickers": np.array(returns.columns)}


def draw_events(panel, n_events: int, rng, est=(-260, -11), evt=(-10, 10), same_day: bool = False):
    """Draw (column, position) pairs with complete data in both windows."""
    Y = panel["Y"]
    T, K = Y.shape
    lo, hi = -est[0], T - evt[1] - 1
    out = []
    day = rng.integers(lo, hi) if same_day else None
    used = set()
    tries = 0
    while len(out) < n_events and tries < 200 * n_events:
        tries += 1
        j = int(rng.integers(K))
        p = day if same_day else int(rng.integers(lo, hi))
        if same_day and j in used:
            continue
        if np.isnan(Y[p + est[0]:p + evt[1] + 1, j]).any():
            continue
        used.add(j)
        out.append((j, p))
    if len(out) < n_events:
        return draw_events(panel, n_events, rng, est, evt, same_day)  # redraw the common day
    return out


def fast_market_model(panel, draws, est=(-260, -11), evt=(-10, 10), effect: float = 0.0,
                      effect_days=(0, 0), var_mult: float = 1.0) -> dict:
    """Market-model event study for simulated events.

    ``effect`` is added to the abnormal returns of ``effect_days``. When
    ``var_mult`` > 1, the abnormal returns of those days are first multiplied
    by sqrt(var_mult), which mimics event-induced variance without changing
    their expected value.
    """
    Y, m, cal = panel["Y"], panel["m"], panel["cal"]
    taus_est = np.arange(est[0], est[1] + 1)
    taus_evt = np.arange(evt[0], evt[1] + 1)
    on = (taus_evt >= effect_days[0]) & (taus_evt <= effect_days[1])
    AR, VV, RES, DE, DV, SIG, DF = [], [], [], [], [], [], []
    for j, p in draws:
        ye, me = Y[p + est[0]:p + est[1] + 1, j], m[p + est[0]:p + est[1] + 1]
        yv, mv = Y[p + evt[0]:p + evt[1] + 1, j], m[p + evt[0]:p + evt[1] + 1]
        fit = fit_predict(ye, me[:, None], yv, mv[:, None])
        ar = fit["ar"].copy()
        ar[on] = ar[on] * np.sqrt(var_mult) + effect
        AR.append(ar); VV.append(fit["V"]); RES.append(fit["resid"])
        DE.append(cal[p + est[0]:p + est[1] + 1].to_numpy()); DV.append(cal[p + evt[0]:p + evt[1] + 1].to_numpy())
        SIG.append(np.sqrt(fit["s2"])); DF.append(fit["df"])
    events = pd.DataFrame({"ticker": [panel["tickers"][j] for j, _ in draws],
                           "event_date": [cal[p] for _, p in draws]})
    return {"events": events, "taus_est": taus_est, "taus_evt": taus_evt, "ar": np.array(AR),
            "V": np.array(VV), "est_resid": np.array(RES), "dates_est": np.array(DE),
            "dates_evt": np.array(DV), "sigma": np.array(SIG), "df": np.array(DF)}


def rejection_rates(panel, n_events: int, n_trials: int, window=(0, 0), effect: float = 0.0,
                    var_mult: float = 1.0, same_day: bool = False,
                    tests=("cs", "patell", "bmp", "kp", "cda", "sign", "gsign", "rank", "grank"),
                    alpha: float = 0.05, seed: int = 0) -> pd.DataFrame:
    """Share of trials in which each test rejects the null at level ``alpha``.

    Returns one row per test with the rejection rate, the shares of
    rejections in the lower and upper tails, and the Monte Carlo standard
    error sqrt(p(1-p)/n_trials).
    """
    rng = np.random.default_rng(seed)
    rec = {k: [] for k in tests}
    for _ in range(n_trials):
        draws = draw_events(panel, n_events, rng, same_day=same_day)
        res = fast_market_model(panel, draws, effect=effect, effect_days=window, var_mult=var_mult)
        for k in tests:
            out = inf.ALL_TESTS[k](res, window)
            rec[k].append((out["p_value"], np.sign(out["statistic"])))
    rows = []
    for k in tests:
        a = np.array(rec[k])
        rej = a[:, 0] < alpha
        rate = rej.mean()
        rows.append((k, rate, np.mean(rej & (a[:, 1] < 0)), np.mean(rej & (a[:, 1] > 0)),
                     np.sqrt(rate * (1 - rate) / n_trials)))
    return pd.DataFrame(rows, columns=["test", "rejection_rate", "lower_tail", "upper_tail", "mc_se"]).set_index("test")
