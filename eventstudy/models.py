"""Normal-return models and the event-study engine.

Notation follows Campbell, Lo and MacKinlay (1997, ch. 4). For an event i with
an estimation window of L_i days and an event window of W days, the normal
return model is the OLS regression

    R_it = Z_it' b_i + e_it,

where Z_it contains a constant and the model's factors. Abnormal returns in the
event window are the prediction errors AR_i = R_i* - Z_i* b_hat_i, whose
covariance matrix, conditional on the regressors, is

    V_i = s_i^2 [ I_W + Z_i* (Z_i' Z_i)^{-1} Z_i*' ].

The second term is the estimation error in b_hat_i. It makes abnormal returns
serially correlated within the event window, which matters for the variance of
cumulative abnormal returns (CARs).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# factors used by each model; 'excess' means that the dependent variable is the
# stock return minus the risk-free rate
MODELS = {
    "constant_mean": {"factors": [], "excess": False},
    "market_adjusted": {"factors": ["mkt"], "excess": False},
    "market": {"factors": ["mkt"], "excess": False},
    "capm": {"factors": ["mkt_rf"], "excess": True},
    "ff3": {"factors": ["mkt_rf", "smb", "hml"], "excess": True},
    "carhart": {"factors": ["mkt_rf", "smb", "hml", "mom"], "excess": True},
    "ff5": {"factors": ["mkt_rf", "smb", "hml", "rmw", "cma"], "excess": True},
}


def fit_predict(y_est, X_est, y_evt, X_evt):
    """OLS normal-return model with an intercept and its event-window forecast.

    Parameters
    ----------
    y_est : (L,) array, returns in the estimation window
    X_est : (L, K) array, factors in the estimation window (K may be 0)
    y_evt : (W,) array, returns in the event window
    X_evt : (W, K) array, factors in the event window

    Returns
    -------
    dict with params, resid (L,), s2 (residual variance with L-K-1 degrees of
    freedom), df, ar (W,), and V (W, W) covariance matrix of the abnormal
    returns under the null hypothesis.
    """
    y_est = np.asarray(y_est, float)
    y_evt = np.asarray(y_evt, float)
    L, W = len(y_est), len(y_evt)
    Z = np.column_stack([np.ones(L), np.asarray(X_est, float).reshape(L, -1)])
    Ze = np.column_stack([np.ones(W), np.asarray(X_evt, float).reshape(W, -1)])
    k = Z.shape[1]
    ZtZ_inv = np.linalg.inv(Z.T @ Z)
    b = ZtZ_inv @ Z.T @ y_est
    resid = y_est - Z @ b
    s2 = resid @ resid / (L - k)
    ar = y_evt - Ze @ b
    V = s2 * (np.eye(W) + Ze @ ZtZ_inv @ Ze.T)
    return {"params": b, "resid": resid, "s2": s2, "df": L - k, "ar": ar, "V": V}


def market_adjusted(y_est, m_est, y_evt, m_evt):
    """Market-adjusted returns: AR = R - R_m, with no parameter estimated."""
    d_est = np.asarray(y_est, float) - np.asarray(m_est, float)
    ar = np.asarray(y_evt, float) - np.asarray(m_evt, float)
    s2 = np.var(d_est, ddof=1)
    W = len(ar)
    return {"params": np.array([0.0, 1.0]), "resid": d_est - d_est.mean(), "s2": s2,
            "df": len(d_est) - 1, "ar": ar, "V": s2 * np.eye(W)}


def run_event_study(events: pd.DataFrame, returns: pd.DataFrame, factors: pd.DataFrame,
                    model: str = "market", estimation_window=(-260, -11),
                    event_window=(-10, 10), min_estimation_obs: int = 200,
                    exclude: pd.DataFrame | None = None, factor_cols=None) -> dict:
    """Estimate abnormal returns for a sample of events.

    Parameters
    ----------
    events : DataFrame with columns ``ticker`` and ``event_date``. The event
        date must already be the session at which the news reaches the market
        (see :func:`eventstudy.timing.event_day`). Other columns are kept.
    returns : DataFrame of simple returns, one column per ticker.
    factors : DataFrame indexed by date with the columns required by ``model``
        (``mkt`` for the market model, ``mkt_rf``, ``smb``, ... and ``rf`` for
        factor models). Its index defines the trading calendar.
    model : key of :data:`MODELS`, or ``'custom'`` together with
        ``factor_cols``, a list of columns of ``factors`` to use as regressors
        (raw returns are used as the dependent variable).
    estimation_window, event_window : inclusive (start, end) in trading days
        relative to the event day. The windows must not overlap.
    min_estimation_obs : minimum number of non-missing estimation days.
    exclude : optional DataFrame with columns ``ticker`` and ``date``. These
        security-days are dropped from estimation windows (but never from event
        windows), for example the days around other announcements of the firm.

    Returns
    -------
    dict with
        events      : DataFrame of retained events (index = event_id) with
                      sigma, df, L and the model parameters
        dropped     : DataFrame of discarded events and the reason
        taus_est, taus_evt : relative days of the two windows
        ar          : (N, W) abnormal returns
        V           : (N, W, W) covariance matrices of abnormal returns
        est_resid   : (N, L) estimation-window residuals (NaN where missing)
        dates_est, dates_evt : calendar dates of every cell
        sigma, df   : (N,) residual standard deviation and degrees of freedom
    """
    if model == "custom":
        if not factor_cols:
            raise ValueError("model='custom' requires factor_cols")
        spec = {"factors": list(factor_cols), "excess": False}
    elif model not in MODELS:
        raise ValueError(f"unknown model {model!r}; choose from {list(MODELS) + ['custom']}")
    else:
        spec = MODELS[model]
    e0, e1 = estimation_window
    w0, w1 = event_window
    if not (e0 < e1 < w0 <= w1):
        raise ValueError("estimation window must end before the event window starts")
    cal = factors.dropna(subset=spec["factors"] or factors.columns[:1]).index
    cal_pos = pd.Series(np.arange(len(cal)), index=cal)
    taus_est = np.arange(e0, e1 + 1)
    taus_evt = np.arange(w0, w1 + 1)
    L, W = len(taus_est), len(taus_evt)
    F = factors.reindex(cal)
    R = returns.reindex(cal)

    excl = {}
    if exclude is not None:
        for t, g in exclude.groupby("ticker"):
            excl[t] = set(pd.to_datetime(g["date"]))
    keep, dropped = [], []
    AR, VV, RES, DE, DV, SIG, DF, PAR = [], [], [], [], [], [], [], []
    for idx, ev in events.reset_index(drop=True).iterrows():
        t, d = ev["ticker"], pd.Timestamp(ev["event_date"])
        if t not in returns.columns:
            dropped.append((idx, t, d, "no return series"))
            continue
        if d not in cal_pos.index:
            dropped.append((idx, t, d, "event date is not a trading day of the calendar"))
            continue
        p = cal_pos[d]
        if p + e0 < 0 or p + w1 >= len(cal):
            dropped.append((idx, t, d, "windows extend beyond the data"))
            continue
        y = R[t]
        if spec["excess"]:
            y = y - F["rf"]
        y_e = y.iloc[p + e0:p + e1 + 1].to_numpy()
        y_v = y.iloc[p + w0:p + w1 + 1].to_numpy()
        X = F[spec["factors"]] if spec["factors"] else pd.DataFrame(index=cal)
        X_e = X.iloc[p + e0:p + e1 + 1].to_numpy()
        X_v = X.iloc[p + w0:p + w1 + 1].to_numpy()
        ok = ~np.isnan(y_e)
        if t in excl:
            ok &= ~np.isin(cal[p + e0:p + e1 + 1], list(excl[t]))
        if ok.sum() < min_estimation_obs:
            dropped.append((idx, t, d, f"only {ok.sum()} estimation-window returns"))
            continue
        if np.isnan(y_v).any():
            dropped.append((idx, t, d, "missing return in the event window"))
            continue
        if model == "market_adjusted":
            fit = market_adjusted(y_e[ok], X_e[ok, 0], y_v, X_v[:, 0])
        else:
            fit = fit_predict(y_e[ok], X_e[ok], y_v, X_v)
        res_full = np.full(L, np.nan)
        res_full[ok] = fit["resid"]
        keep.append(idx)
        AR.append(fit["ar"]); VV.append(fit["V"]); RES.append(res_full)
        DE.append(cal[p + e0:p + e1 + 1].to_numpy()); DV.append(cal[p + w0:p + w1 + 1].to_numpy())
        SIG.append(np.sqrt(fit["s2"])); DF.append(fit["df"]); PAR.append(fit["params"])

    ev_out = events.reset_index(drop=True).loc[keep].copy()
    ev_out["sigma"] = SIG
    ev_out["df"] = DF
    ev_out["L"] = [int(np.sum(~np.isnan(r))) for r in RES]
    names = ["alpha"] + (spec["factors"] if model != "market_adjusted" else ["beta_fixed"])
    if model == "market":
        names = ["alpha", "beta"]
    for j, nm in enumerate(names):
        ev_out[nm] = [pp[j] for pp in PAR] if PAR else []
    ev_out = ev_out.reset_index(drop=True)
    ev_out.index.name = "event_id"
    return {
        "model": model,
        "events": ev_out,
        "dropped": pd.DataFrame(dropped, columns=["row", "ticker", "event_date", "reason"]),
        "taus_est": taus_est,
        "taus_evt": taus_evt,
        "ar": np.array(AR).reshape(-1, W),
        "V": np.array(VV).reshape(-1, W, W),
        "est_resid": np.array(RES).reshape(-1, L),
        "dates_est": np.array(DE).reshape(-1, L),
        "dates_evt": np.array(DV).reshape(-1, W),
        "sigma": np.array(SIG),
        "df": np.array(DF),
    }


def _window_mask(res, window):
    a, b = window
    taus = res["taus_evt"]
    if a < taus[0] or b > taus[-1]:
        raise ValueError(f"window {window} lies outside the event window {taus[0], taus[-1]}")
    return (taus >= a) & (taus <= b)


def car(res: dict, window) -> pd.DataFrame:
    """Cumulative abnormal returns over ``window`` with their variances.

    var_car uses the full prediction-error covariance matrix, so it includes
    the estimation error of the normal-return model. scar = car/sqrt(var_car)
    is the standardized CAR of Mikkelson and Partch (1988); under the null it
    has a Student t distribution with ``df`` degrees of freedom.
    """
    m = _window_mask(res, window)
    c = res["ar"][:, m].sum(axis=1)
    v = np.array([V[np.ix_(m, m)].sum() for V in res["V"]])
    out = res["events"][["ticker", "event_date"]].copy()
    out["car"] = c
    out["var_car"] = v
    out["scar"] = c / np.sqrt(v)
    out["df"] = res["df"]
    return out


def aar(res: dict) -> pd.DataFrame:
    """Average abnormal returns by event day, with the cumulated path.

    ``se_cs`` is the cross-sectional standard error of AAR on each day, which
    is valid only if abnormal returns are independent across events.
    """
    A = res["ar"]
    n = np.sum(~np.isnan(A), axis=0)
    mean = np.nanmean(A, axis=0)
    sd = np.nanstd(A, axis=0, ddof=1)
    out = pd.DataFrame({"aar": mean, "se_cs": sd / np.sqrt(n), "n": n}, index=res["taus_evt"])
    out["caar"] = out["aar"].cumsum()
    out.index.name = "tau"
    return out


def ar_long(res: dict) -> pd.DataFrame:
    """Event-window abnormal returns in long format (one row per event-day)."""
    N, W = res["ar"].shape
    sd = np.sqrt(np.stack([np.diag(V) for V in res["V"]])) if N else np.empty((0, W))
    df = pd.DataFrame({
        "event_id": np.repeat(np.arange(N), W),
        "tau": np.tile(res["taus_evt"], N),
        "date": res["dates_evt"].ravel(),
        "ar": res["ar"].ravel(),
        "sar": (res["ar"] / sd).ravel(),
    })
    return df.merge(res["events"][["ticker", "event_date"]], left_on="event_id", right_index=True)


def subset(res: dict, mask) -> dict:
    """Restrict an event-study result to the events selected by ``mask``."""
    mask = np.asarray(mask, bool)
    out = dict(res)
    for k in ["ar", "V", "est_resid", "dates_est", "dates_evt", "sigma", "df"]:
        out[k] = res[k][mask]
    ev = res["events"].loc[mask].reset_index(drop=True)
    ev.index.name = "event_id"
    out["events"] = ev
    return out


# ---------------------------------------------------------------------------
# Betas for non-synchronous trading
# ---------------------------------------------------------------------------

def scholes_williams_beta(r, m) -> float:
    """Scholes and Williams (1977) beta from lagged, contemporaneous and lead slopes."""
    r, m = np.asarray(r, float), np.asarray(m, float)

    def slope(y, x):
        x = x - x.mean()
        return float(x @ (y - y.mean()) / (x @ x))

    b_lag = slope(r[1:], m[:-1])
    b_0 = slope(r, m)
    b_lead = slope(r[:-1], m[1:])
    rho = np.corrcoef(m[:-1], m[1:])[0, 1]
    return (b_lag + b_0 + b_lead) / (1 + 2 * rho)


def dimson_beta(r, m, lags: int = 1) -> float:
    """Dimson (1979) aggregated-coefficients beta with ``lags`` leads and lags."""
    r, m = np.asarray(r, float), np.asarray(m, float)
    T = len(r)
    cols = [m[lags + j: T - lags + j] for j in range(-lags, lags + 1)]
    X = np.column_stack([np.ones(T - 2 * lags)] + cols)
    b = np.linalg.lstsq(X, r[lags:T - lags], rcond=None)[0]
    return float(b[1:].sum())
