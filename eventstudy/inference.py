"""Test statistics for abnormal returns.

All functions take the result dictionary returned by
:func:`eventstudy.models.run_event_study` and an inclusive event window
(tau_a, tau_b). Each returns a dict with the statistic, its p-value
(two-sided), the reference distribution and the number of events.

References: Brown and Warner (1980, 1985), Patell (1976), Mikkelson and
Partch (1988), Boehmer, Musumeci and Poulsen (1991), Corrado (1989),
Corrado and Zivney (1992), Cowan (1992), Kolari and Pynnonen (2010, 2011).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .models import car, _window_mask


def _out(name, stat, p, dist, n, **extra):
    d = {"test": name, "statistic": float(stat), "p_value": float(p), "distribution": dist, "n": int(n)}
    d.update(extra)
    return d


def _p_t(t, df):
    return 2 * stats.t.sf(abs(t), df)


def _p_z(z):
    return 2 * stats.norm.sf(abs(z))


# ---------------------------------------------------------------------------
# Parametric tests
# ---------------------------------------------------------------------------

def cross_sectional_t(res, window):
    """Cross-sectional t test on CARs (Brown and Warner, 1985).

    Uses the cross-sectional standard deviation of the CARs. It is robust to
    event-induced variance but NOT to cross-sectional correlation: a shock
    common to all events moves every CAR in the same direction, does not widen
    their dispersion, and therefore does not enter the denominator.
    """
    c = car(res, window)["car"].to_numpy()
    n = len(c)
    t = c.mean() / (c.std(ddof=1) / np.sqrt(n))
    return _out("Cross-sectional t", t, _p_t(t, n - 1), f"t({n - 1})", n, caar=c.mean())


def patell(res, window):
    """Patell (1976) standardized residual test, multi-day version.

    Each CAR is standardized by its own prediction-error standard deviation
    (including estimation error). Under the null, a standardized CAR follows a
    t distribution with df_i degrees of freedom, whose variance is
    df_i / (df_i - 2). The statistic is sum(SCAR) / sqrt(sum(df/(df-2))).
    It assumes no event-induced variance and no cross-correlation.
    """
    c = car(res, window)
    df = c["df"].to_numpy(float)
    z = c["scar"].sum() / np.sqrt(np.sum(df / (df - 2)))
    return _out("Patell Z", z, _p_z(z), "N(0,1)", len(c))


def bmp(res, window):
    """Boehmer, Musumeci and Poulsen (1991) standardized cross-sectional test.

    A t test on the standardized CARs: standardization gives each event a
    weight that is inversely proportional to its volatility, and the
    cross-sectional variance makes the test robust to event-induced variance.
    """
    s = car(res, window)["scar"].to_numpy()
    n = len(s)
    t = s.mean() / (s.std(ddof=1) / np.sqrt(n))
    return _out("BMP t", t, _p_t(t, n - 1), f"t({n - 1})", n)


def average_residual_correlation(res, min_overlap: int = 60) -> float:
    """Average pairwise correlation of estimation-window residuals.

    Residuals are aligned in calendar time, so the correlation is only
    informative for events whose windows overlap in calendar time. Pairs with
    fewer than ``min_overlap`` common days are ignored.
    """
    frames = {}
    for i in range(len(res["sigma"])):
        s = pd.Series(res["est_resid"][i], index=pd.DatetimeIndex(res["dates_est"][i]))
        frames[i] = s
    R = pd.DataFrame(frames)
    C = R.corr(min_periods=min_overlap).to_numpy()
    iu = np.triu_indices_from(C, k=1)
    return float(np.nanmean(C[iu]))


def kolari_pynnonen_bmp(res, window, r_bar: float | None = None):
    """BMP test adjusted for cross-correlation (Kolari and Pynnonen, 2010).

    t_KP = t_BMP * sqrt((1 - r) / (1 + (n - 1) r)), where r is the average
    correlation of the standardized residuals. The adjustment is derived for
    events that share the same event day; with dispersed event dates the
    calendar-time correlation overstates the dependence among CARs.
    """
    b = bmp(res, window)
    r = average_residual_correlation(res) if r_bar is None else r_bar
    # A negative average correlation cannot be estimated reliably and can make
    # the variance factor negative; it is truncated at zero (no adjustment).
    r = max(r, 0.0)
    n = b["n"]
    t = b["statistic"] * np.sqrt((1 - r) / (1 + (n - 1) * r))
    return _out("Kolari-Pynnonen adjusted BMP", t, _p_t(t, n - 1), f"t({n - 1})", n, r_bar=r)


def crude_dependence(res, window):
    """Brown and Warner (1980, 1985) crude dependence adjustment.

    The standard deviation of the average abnormal return is estimated from
    the time series of equally weighted average residuals in the estimation
    window (aligned in event time). Any correlation across events inflates
    that time series and is therefore reflected in the denominator.
    """
    m = _window_mask(res, window)
    Lw = int(m.sum())
    caar = np.nanmean(res["ar"][:, m], axis=0).sum()
    aar_est = np.nanmean(res["est_resid"], axis=0)
    aar_est = aar_est[~np.isnan(aar_est)]
    s = np.std(aar_est, ddof=1)
    t = caar / (np.sqrt(Lw) * s)
    df = len(aar_est) - 1
    return _out("Crude dependence adjustment t", t, _p_t(t, df), f"t({df})", res["ar"].shape[0])


def date_clustered_t(res, window):
    """t test of mean CAR with standard errors clustered by event date.

    Events announced on the same calendar day form one cluster, so a common
    shock on that day is counted once. Valid when the number of distinct
    event dates is large.
    """
    c = car(res, window)
    g = pd.to_datetime(c["event_date"]).to_numpy()
    x = c["car"].to_numpy()
    n = len(x)
    u = x - x.mean()
    sums = pd.Series(u).groupby(g).sum().to_numpy()
    G = len(sums)
    var = (G / (G - 1)) * np.sum(sums ** 2) / n ** 2
    t = x.mean() / np.sqrt(var)
    return _out("Date-clustered t", t, _p_t(t, G - 1), f"t({G - 1})", n, clusters=G)


# ---------------------------------------------------------------------------
# Nonparametric tests
# ---------------------------------------------------------------------------

def sign_test(res, window):
    """Sign test: is the share of positive CARs equal to one half?"""
    c = car(res, window)["car"].to_numpy()
    n = len(c)
    k = int((c > 0).sum())
    p = stats.binomtest(k, n, 0.5).pvalue
    z = (k - 0.5 * n) / np.sqrt(0.25 * n)
    return _out("Sign test", z, p, "exact binomial(n, 0.5)", n, n_positive=k)


def generalized_sign(res, window):
    """Generalized sign test (Cowan, 1992).

    The null share of positive CARs is the average share of positive
    residuals in the estimation window, p_hat, instead of 0.5. Daily returns
    are positively skewed, so a zero-mean residual is positive LESS than half
    of the time: p_hat is usually below 0.5.
    """
    c = car(res, window)["car"].to_numpy()
    n = len(c)
    k = int((c > 0).sum())
    E = res["est_resid"]
    p_hat = float(np.nanmean(np.nanmean(E > 0, axis=1, where=~np.isnan(E))))
    z = (k - n * p_hat) / np.sqrt(n * p_hat * (1 - p_hat))
    p_exact = stats.binomtest(k, n, p_hat).pvalue
    return _out("Generalized sign Z", z, p_exact, "binomial(n, p_hat)", n, n_positive=k,
                p_hat=p_hat, p_normal=_p_z(z))


def corrado_rank(res, window):
    """Rank test of Corrado (1989), with the standardized ranks of Corrado and
    Zivney (1992) and the multi-day aggregation of Cowan (1992).

    For each event, the residuals of the estimation window and the abnormal
    returns of the event window are ranked together. U = rank/(T_i + 1) - 1/2
    has mean zero under the null. Mean ranks are averaged across events for
    each relative day, and S_U is their standard deviation over all days.
    """
    E, A = res["est_resid"], res["ar"]
    N, L = E.shape
    W = A.shape[1]
    U = np.full((N, L + W), np.nan)
    for i in range(N):
        x = np.concatenate([E[i], A[i]])
        ok = ~np.isnan(x)
        r = stats.rankdata(x[ok])
        U[i, ok] = r / (ok.sum() + 1) - 0.5
    ubar = np.nanmean(U, axis=0)
    s_u = np.sqrt(np.nanmean(ubar ** 2))
    m = _window_mask(res, window)
    ub_evt = ubar[L:][m]
    z = ub_evt.sum() / (np.sqrt(m.sum()) * s_u)
    return _out("Corrado rank Z", z, _p_z(z), "N(0,1)", N)


def grank(res, window):
    """Generalized rank test GRANK-T of Kolari and Pynnonen (2011).

    1. Standardize estimation-window residuals by sigma_i and the event-window
       CAR by its prediction-error standard deviation (SCAR_i).
    2. Re-standardize SCAR_i by its cross-sectional standard deviation; this
       absorbs event-induced volatility, as in the BMP test.
    3. Treat the re-standardized CAR as one observation (day 0) appended to the
       estimation-window series and rank the L_i + 1 values of each event.
    4. Z = Ubar_0 / S_U, where S_U uses the time series of mean ranks over all
       L + 1 days; t = Z sqrt((T-2)/(T-1-Z^2)) follows t(T-2).
    Because ranks are averaged across events within each day, correlation
    among events on the same day is reflected in S_U.
    """
    c = car(res, window)
    scar = c["scar"].to_numpy()
    scar_star = scar / scar.std(ddof=1)
    E = res["est_resid"] / res["sigma"][:, None]
    N, L = E.shape
    U = np.full((N, L + 1), np.nan)
    for i in range(N):
        x = np.append(E[i], scar_star[i])
        ok = ~np.isnan(x)
        r = stats.rankdata(x[ok])
        U[i, ok] = r / (ok.sum() + 1) - 0.5
    n_t = np.sum(~np.isnan(U), axis=0)
    ubar = np.nanmean(U, axis=0)
    T = L + 1
    s_u = np.sqrt(np.sum((n_t / N) * ubar ** 2) / T)
    z = ubar[-1] / s_u
    t = z * np.sqrt((T - 2) / (T - 1 - z ** 2))
    return _out("GRANK t", t, _p_t(t, T - 2), f"t({T - 2})", N)


ALL_TESTS = {
    "cs": cross_sectional_t,
    "patell": patell,
    "bmp": bmp,
    "kp": kolari_pynnonen_bmp,
    "cda": crude_dependence,
    "clustered": date_clustered_t,
    "sign": sign_test,
    "gsign": generalized_sign,
    "rank": corrado_rank,
    "grank": grank,
}


def test_table(res, window, tests=("cs", "patell", "bmp", "cda", "clustered", "sign", "gsign", "rank", "grank"),
               **kwargs) -> pd.DataFrame:
    """Run several tests on one window and collect them in a table."""
    rows = []
    for k in tests:
        f = ALL_TESTS[k]
        rows.append(f(res, window, **kwargs.get(k, {})))
    df = pd.DataFrame(rows).set_index("test")
    cols = ["statistic", "p_value", "distribution", "n"]
    return df[cols + [c for c in df.columns if c not in cols]]
