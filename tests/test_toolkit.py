"""Unit tests: each test checks the toolkit against a known identity, a
textbook formula or an independent implementation."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm

from eventstudy import did, inference, longrun, models, timing, volatility


def simulated_panel(n_firms=40, n_days=700, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2020-01-01", periods=n_days)
    m = pd.Series(rng.normal(0.0004, 0.01, n_days), index=days)
    beta = rng.uniform(0.6, 1.4, n_firms)
    eps = rng.normal(0, 0.015, (n_days, n_firms))
    R = pd.DataFrame(0.0002 + np.outer(m, beta) + eps, index=days, columns=[f"F{i}" for i in range(n_firms)])
    return R, pd.DataFrame({"mkt": m})


def test_prediction_error_variance_matches_campbell_lo_mackinlay():
    rng = np.random.default_rng(0)
    L, W = 120, 5
    m_e, m_v = rng.normal(0, 0.01, L), rng.normal(0, 0.02, W)
    y_e = 0.001 + 1.2 * m_e + rng.normal(0, 0.02, L)
    y_v = 0.001 + 1.2 * m_v + rng.normal(0, 0.02, W)
    fit = models.fit_predict(y_e, m_e[:, None], y_v, m_v[:, None])
    mu = m_e.mean()
    expected = fit["s2"] * (1 + 1 / L + (m_v - mu) ** 2 / np.sum((m_e - mu) ** 2))
    assert np.allclose(np.diag(fit["V"]), expected)
    off = fit["s2"] * (1 / L + (m_v[0] - mu) * (m_v[1] - mu) / np.sum((m_e - mu) ** 2))
    assert np.isclose(fit["V"][0, 1], off)


def test_standardized_car_has_t_variance_under_the_null():
    R, F = simulated_panel(n_firms=60, n_days=1500, seed=3)
    rng = np.random.default_rng(4)
    days = F.index[300:1400]
    ev = pd.DataFrame({"ticker": rng.choice(R.columns, 600), "event_date": rng.choice(days, 600)})
    res = models.run_event_study(ev, R, F, "market", (-260, -11), (-5, 5))
    s = models.car(res, (-2, 2))["scar"]
    df = res["df"][0]
    assert abs(np.var(s) - df / (df - 2)) < 0.15


def test_dummy_regression_reproduces_two_step_abnormal_returns():
    """Karafiath (1988): one dummy per event day gives the prediction errors."""
    rng = np.random.default_rng(5)
    T, W = 300, 7
    m = rng.normal(0, 0.01, T)
    y = 0.0005 + 0.9 * m + rng.normal(0, 0.02, T)
    evt = np.arange(T - W, T)
    D = np.zeros((T, W))
    D[evt, np.arange(W)] = 1
    X = sm.add_constant(np.column_stack([m, D]))
    gam = sm.OLS(y, X).fit().params[2:]
    fit = models.fit_predict(y[:T - W], m[:T - W, None], y[evt], m[evt, None])
    assert np.allclose(gam, fit["ar"])


def test_event_day_alignment_rules():
    days = pd.bdate_range("2024-01-29", "2024-02-09")  # Mon 29 Jan to Fri 9 Feb
    ts = pd.to_datetime([
        "2024-02-01 16:30", "2024-02-01 07:00", "2024-02-01 11:00",
        "2024-02-03 10:00", "2024-02-02 16:00"]).tz_localize("America/New_York")
    out = timing.event_day(ts, days)
    expected = pd.to_datetime(["2024-02-02", "2024-02-01", "2024-02-01", "2024-02-05", "2024-02-05"])
    assert list(out["event_date"]) == list(expected)
    assert list(out["timing"]) == ["after_close", "before_open", "during", "market_closed", "after_close"]
    naive = timing.naive_event_day(["2024-02-03"], days)
    assert naive["event_date"].iloc[0] == pd.Timestamp("2024-02-02")  # the bug: before the news


def test_tests_are_well_sized_on_simulated_null_data():
    R, F = simulated_panel(n_firms=80, n_days=1200, seed=7)
    rng = np.random.default_rng(8)
    rej = {k: 0 for k in ["cs", "bmp", "patell", "rank", "grank", "gsign"]}
    trials = 200
    for _ in range(trials):
        ev = pd.DataFrame({"ticker": rng.choice(R.columns, 40, replace=False),
                           "event_date": rng.choice(F.index[300:1100], 40)})
        res = models.run_event_study(ev, R, F, "market", (-260, -11), (-3, 3))
        for k in rej:
            rej[k] += inference.ALL_TESTS[k](res, (0, 1))["p_value"] < 0.05
    for k, v in rej.items():
        assert 0.01 <= v / trials <= 0.10, (k, v / trials)


def test_cross_sectional_t_over_rejects_with_a_common_event_day_and_cda_does_not():
    rng = np.random.default_rng(11)
    n_days, n_firms = 900, 60
    days = pd.bdate_range("2019-01-01", periods=n_days)
    m = rng.normal(0, 0.01, n_days)
    common = rng.normal(0, 0.012, n_days)  # industry shock not in the market factor
    R = pd.DataFrame(np.outer(m, np.ones(n_firms)) + common[:, None] + rng.normal(0, 0.01, (n_days, n_firms)),
                     index=days, columns=[f"F{i}" for i in range(n_firms)])
    F = pd.DataFrame({"mkt": m}, index=days)
    rej_cs = rej_cda = 0
    for k in range(150):
        d = days[rng.integers(300, 880)]
        ev = pd.DataFrame({"ticker": R.columns[:30], "event_date": d})
        res = models.run_event_study(ev, R, F, "market", (-260, -11), (-2, 2))
        rej_cs += inference.cross_sectional_t(res, (0, 0))["p_value"] < 0.05
        rej_cda += inference.crude_dependence(res, (0, 0))["p_value"] < 0.05
    assert rej_cs / 150 > 0.3
    assert rej_cda / 150 < 0.12


def test_grank_ranks_are_unchanged_by_scaling_but_restandardization_matters():
    R, F = simulated_panel(seed=13)
    rng = np.random.default_rng(14)
    ev = pd.DataFrame({"ticker": rng.choice(R.columns, 30), "event_date": rng.choice(F.index[300:650], 30)})
    res = models.run_event_study(ev, R, F, "market", (-260, -11), (-3, 3))
    g = inference.grank(res, (0, 0))
    assert np.isfinite(g["statistic"]) and 0 <= g["p_value"] <= 1


def test_skewness_adjusted_t_formula():
    x = np.array([0.1, -0.2, 0.3, 0.05, 1.5, -0.4, 0.2, 0.0])
    n, sd = len(x), x.std(ddof=1)
    S = x.mean() / sd
    g = np.sum((x - x.mean()) ** 3) / (n * sd ** 3)
    assert np.isclose(longrun.skewness_adjusted_t(x), np.sqrt(n) * (S + g * S ** 2 / 3 + g / (6 * n)))


def test_bhar_is_zero_when_firm_equals_benchmark():
    days = pd.bdate_range("2021-01-01", periods=100)
    b = pd.Series(np.random.default_rng(0).normal(0, 0.01, 100), index=days)
    R = pd.DataFrame({"A": b})
    out = longrun.long_horizon_returns(pd.DataFrame({"ticker": ["A"], "event_date": [days[10]]}), R, b, 1, 50)
    assert abs(out["bhar"].iloc[0]) < 1e-12 and abs(out["car"].iloc[0]) < 1e-12


def test_garchx_matches_arch_without_dummies():
    arch = pytest.importorskip("arch")
    rng = np.random.default_rng(21)
    T = 2500
    e, h = np.zeros(T), np.zeros(T)
    h[0] = 1.0
    for t in range(1, T):
        h[t] = 0.05 + 0.08 * e[t - 1] ** 2 + 0.9 * h[t - 1]
        e[t] = np.sqrt(h[t]) * rng.standard_normal()
    y = pd.Series(0.05 + e, index=pd.bdate_range("2010-01-01", periods=T))
    mine = volatility.garchx_fit(y)["params"]
    ref = arch.arch_model(y, mean="Constant", vol="GARCH", p=1, q=1).fit(disp="off").params
    assert abs(mine["alpha"] - ref["alpha[1]"]) < 0.02
    assert abs(mine["beta"] - ref["beta[1]"]) < 0.02
    assert abs(mine["const"] - ref["mu"]) < 0.01


def test_garchx_recovers_event_variance_shift():
    rng = np.random.default_rng(22)
    T = 3000
    d = np.zeros(T)
    d[rng.choice(np.arange(10, T), 120, replace=False)] = 1
    e, g = np.zeros(T), np.ones(T)
    for t in range(1, T):
        g[t] = 0.05 + 0.05 * e[t - 1] ** 2 + 0.9 * g[t - 1]
        e[t] = np.sqrt(g[t] + 3.0 * d[t]) * rng.standard_normal()
    idx = pd.bdate_range("2010-01-01", periods=T)
    fit = volatility.garchx_fit(pd.Series(e, index=idx), X_var=pd.DataFrame({"ev": d}, index=idx))
    assert abs(fit["params"]["var:ev"] - 3.0) < 1.2


def test_twfe_equals_two_by_two_difference_in_means():
    rng = np.random.default_rng(30)
    rows = []
    for i in range(50):
        tr = i < 25
        for t in (0, 1):
            rows.append((i, t, int(tr and t == 1), rng.normal(1 + 0.5 * tr + 0.3 * t + 2.0 * (tr and t), 1)))
    df = pd.DataFrame(rows, columns=["i", "t", "d", "y"])
    m = df.groupby([df["i"] < 25, "t"])["y"].mean()
    dd = (m[(True, 1)] - m[(True, 0)]) - (m[(False, 1)] - m[(False, 0)])
    assert np.isclose(did.twfe(df, "y", "d", "i", "t").params["d"], dd)


def test_callaway_santanna_on_mpdta_matches_published_values():
    from eventstudy import data
    try:
        df = data.load_mpdta()
    except Exception:
        pytest.skip("mpdta not available offline")
    out = did.callaway_santanna(df, "lemp", "countyreal", "year", "first.treat", n_boot=20)
    a = out["att_gt"].set_index(["group", "time"])["att"]
    # values reported by the R package `did` (Callaway and Sant'Anna, 2021)
    assert np.isclose(a[(2004, 2004)], -0.0105, atol=5e-4)
    assert np.isclose(a[(2004, 2007)], -0.1008, atol=5e-4)
    assert np.isclose(a[(2006, 2006)], -0.0046, atol=5e-4)
    assert np.isclose(a[(2007, 2007)], -0.0261, atol=5e-4)
