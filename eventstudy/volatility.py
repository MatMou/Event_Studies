"""GARCH(1,1) with event dummies in the mean and in the variance equation.

    y_t = x_t' b + e_t,          e_t | F_{t-1} ~ N(0, h_t)
    h_t = omega + alpha e_{t-1}^2 + beta h_{t-1} + d_t' delta

The dummies d_t shift the conditional variance on event days (Savickas, 2003
uses this idea to standardize abnormal returns). Parameters are estimated by
Gaussian quasi-maximum likelihood; standard errors are the robust sandwich of
Bollerslev and Wooldridge (1992), computed from numerical derivatives.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import optimize, stats


def _unpack(theta, km, kv):
    b = theta[:km]
    omega, alpha, beta = theta[km:km + 3]
    delta = theta[km + 3:km + 3 + kv]
    return b, omega, alpha, beta, delta


def _loglik_obs(theta, y, Xm, Xv, h0):
    km, kv = Xm.shape[1], Xv.shape[1]
    b, omega, alpha, beta, delta = _unpack(theta, km, kv)
    e = y - Xm @ b
    shift = Xv @ delta if kv else np.zeros(len(y))
    T = len(y)
    h = np.empty(T)
    h[0] = h0 + shift[0]
    for t in range(1, T):
        h[t] = omega + alpha * e[t - 1] ** 2 + beta * (h[t - 1] - shift[t - 1]) + shift[t]
    return -0.5 * (np.log(2 * np.pi) + np.log(np.maximum(h, 1e-300)) + e ** 2 / h), h, e


def garchx_fit(y, X_mean: pd.DataFrame | None = None, X_var: pd.DataFrame | None = None) -> dict:
    """Fit the GARCH(1,1)-X model by quasi-maximum likelihood.

    Parameters
    ----------
    y : Series of returns (percent units are numerically convenient)
    X_mean : regressors of the mean equation (a constant is added)
    X_var : event dummies (or other non-negative variables) of the variance
        equation. In this implementation the variance shift is transitory: it
        raises h_t on the event day without feeding into h_{t+1} (the
        recursion removes the shift before applying beta). This keeps delta
        interpretable as the extra variance of an event day.

    Returns
    -------
    dict with params (Series), se (robust), tstat, pvalue, loglik,
    conditional variance h (Series) and residuals e (Series).
    """
    y = pd.Series(y).astype(float)
    idx = y.index
    Xm = pd.DataFrame({"const": 1.0}, index=idx)
    if X_mean is not None:
        Xm = Xm.join(pd.DataFrame(X_mean).reindex(idx).astype(float))
    Xv = pd.DataFrame(index=idx) if X_var is None else pd.DataFrame(X_var).reindex(idx).astype(float)
    ok = y.notna() & Xm.notna().all(axis=1) & Xv.notna().all(axis=1)
    y, Xm, Xv = y[ok], Xm[ok], Xv[ok]
    yv, Xmv, Xvv = y.to_numpy(), Xm.to_numpy(), Xv.to_numpy()
    km, kv = Xmv.shape[1], Xvv.shape[1]

    b0 = np.linalg.lstsq(Xmv, yv, rcond=None)[0]
    v0 = np.var(yv - Xmv @ b0)
    theta0 = np.concatenate([b0, [0.05 * v0, 0.08, 0.88], np.zeros(kv)])
    bounds = [(None, None)] * km + [(1e-8 * v0, None), (0.0, 0.999), (0.0, 0.999)] + [(None, None)] * kv

    def negll(th):
        ll, h, _ = _loglik_obs(th, yv, Xmv, Xvv, v0)
        if np.any(h <= 0) or th[km + 1] + th[km + 2] >= 0.9999:
            return 1e12
        return -ll.sum()

    cons = [{"type": "ineq", "fun": lambda th: 0.9999 - th[km + 1] - th[km + 2]}]
    r = optimize.minimize(negll, theta0, method="SLSQP", bounds=bounds, constraints=cons,
                          options={"maxiter": 2000, "ftol": 1e-10})
    th = r.x

    # robust (sandwich) covariance from numerical scores and Hessian
    def scores(t):
        k = len(t)
        G = np.empty((len(yv), k))
        for j in range(k):
            step = 1e-5 * max(abs(t[j]), 1e-3)
            tp, tm = t.copy(), t.copy()
            tp[j] += step
            tm[j] -= step
            G[:, j] = (_loglik_obs(tp, yv, Xmv, Xvv, v0)[0] - _loglik_obs(tm, yv, Xmv, Xvv, v0)[0]) / (2 * step)
        return G

    G = scores(th)
    k = len(th)
    H = np.empty((k, k))
    for j in range(k):
        step = 1e-4 * max(abs(th[j]), 1e-3)
        tp, tm = th.copy(), th.copy()
        tp[j] += step
        tm[j] -= step
        H[:, j] = (scores(tp).sum(axis=0) - scores(tm).sum(axis=0)) / (2 * step)
    H = 0.5 * (H + H.T)
    Hinv = np.linalg.pinv(-H)
    cov = Hinv @ (G.T @ G) @ Hinv
    se = np.sqrt(np.maximum(np.diag(cov), 0))

    names = list(Xm.columns) + ["omega", "alpha", "beta"] + [f"var:{c}" for c in Xv.columns]
    ll, h, e = _loglik_obs(th, yv, Xmv, Xvv, v0)
    params = pd.Series(th, index=names)
    se = pd.Series(se, index=names)
    tstat = params / se
    return {"params": params, "se": se, "tstat": tstat,
            "pvalue": pd.Series(2 * stats.norm.sf(np.abs(tstat)), index=names),
            "loglik": float(ll.sum()), "converged": bool(r.success),
            "h": pd.Series(h, index=y.index), "e": pd.Series(e, index=y.index), "nobs": len(yv)}


def summary_table(fit: dict) -> pd.DataFrame:
    """Coefficient table of a GARCH-X fit."""
    return pd.DataFrame({"coef": fit["params"], "robust_se": fit["se"],
                         "t": fit["tstat"], "p_value": fit["pvalue"]})
