"""Difference-in-differences estimators for panel data.

Implements the static and dynamic two-way fixed effects (TWFE) regressions,
the group-time average treatment effects of Callaway and Sant'Anna (2021)
without covariates, and the interaction-weighted estimator of Sun and
Abraham (2021). Units that are never treated must have ``first_treat`` equal
to 0 (the convention of the R package ``did``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from linearmodels.panel import PanelOLS


def twfe(df, y, d, unit, time):
    """Static TWFE: y_it = a_i + l_t + delta d_it + e_it, SEs clustered by unit."""
    p = df.set_index([unit, time])
    return PanelOLS(p[y], p[[d]], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True)


def event_time_dummies(df, unit, time, first_treat, leads: int, lags: int, ref: int = -1):
    """Relative-time indicators for treated units with binned end points.

    Relative times below -leads are pooled into the bin -leads, and above
    +lags into the bin +lags (Schmidheiny and Siegloch, 2023), so that the
    omitted category is exactly ``ref``.
    """
    rel = np.where(df[first_treat] > 0, df[time] - df[first_treat], np.nan)
    rel = np.clip(rel, -leads, lags)
    cols = {}
    for k in range(-leads, lags + 1):
        if k == ref:
            continue
        cols[f"rel_{k}"] = ((rel == k) & ~np.isnan(rel)).astype(float)
    return pd.DataFrame(cols, index=df.index)


def event_study_twfe(df, y, unit, time, first_treat, leads: int, lags: int, ref: int = -1):
    """Dynamic TWFE regression. Returns a DataFrame of coefficients by relative time."""
    D = event_time_dummies(df, unit, time, first_treat, leads, lags, ref)
    data = pd.concat([df[[unit, time, y]], D], axis=1).set_index([unit, time])
    fit = PanelOLS(data[y], data[list(D.columns)], entity_effects=True, time_effects=True).fit(
        cov_type="clustered", cluster_entity=True)
    out = pd.DataFrame({"coef": fit.params, "se": fit.std_errors})
    out["rel_time"] = [int(c.split("_")[1]) for c in out.index]
    ref_row = pd.DataFrame({"coef": [0.0], "se": [0.0], "rel_time": [ref]}, index=[f"rel_{ref}"])
    return pd.concat([out, ref_row]).sort_values("rel_time").set_index("rel_time")


def _att_gt_point(wide: pd.DataFrame, groups: pd.Series, control: str = "never"):
    """ATT(g, t) for every cohort g and period t, with a universal base period g-1."""
    periods = list(wide.columns)
    cohorts = sorted(g for g in groups.unique() if g > 0)
    rows = []
    for g in cohorts:
        if g - 1 not in periods:
            continue
        base = g - 1
        treated = groups == g
        for t in periods:
            if t == base:
                continue
            if control == "never":
                ctrl = groups == 0
            else:  # not yet treated in both t and the base period
                ctrl = (groups == 0) | (groups > max(t, base))
            dy_tr = (wide.loc[treated, t] - wide.loc[treated, base]).mean()
            dy_c = (wide.loc[ctrl, t] - wide.loc[ctrl, base]).mean()
            rows.append((g, t, dy_tr - dy_c, int(treated.sum())))
    return pd.DataFrame(rows, columns=["group", "time", "att", "n_group"])


def _aggregate(att: pd.DataFrame) -> dict:
    post = att[att["time"] >= att["group"]]
    w = post["n_group"]
    simple = float(np.sum(post["att"] * w) / np.sum(w))
    att = att.assign(e=att["time"] - att["group"])
    dyn = att.groupby("e").apply(lambda s: np.sum(s["att"] * s["n_group"]) / s["n_group"].sum(),
                                 include_groups=False)
    return {"simple": simple, "dynamic": dyn}


def callaway_santanna(df, y, unit, time, first_treat, control: str = "never",
                      n_boot: int = 999, seed: int = 0) -> dict:
    """Group-time ATTs of Callaway and Sant'Anna (2021), unconditional version.

    ATT(g,t) = E[Y_t - Y_{g-1} | G = g] - E[Y_t - Y_{g-1} | C], where C is the
    never-treated group (``control='never'``) or the not-yet-treated units.
    Standard errors come from a unit-level (cluster) bootstrap. Aggregations:
    'simple' weights post-treatment ATT(g,t) by cohort size; 'dynamic'
    averages by event time e = t - g.
    """
    wide = df.pivot(index=unit, columns=time, values=y)
    groups = df.groupby(unit)[first_treat].first().reindex(wide.index)
    att = _att_gt_point(wide, groups, control)
    agg = _aggregate(att)
    rng = np.random.default_rng(seed)
    ids = np.arange(len(wide))
    boot_att, boot_simple, boot_dyn = [], [], []
    for _ in range(n_boot):
        s = rng.choice(ids, len(ids), replace=True)
        wb, gb = wide.iloc[s].reset_index(drop=True), groups.iloc[s].reset_index(drop=True)
        ab = _att_gt_point(wb, gb, control)
        boot_att.append(ab["att"].to_numpy())
        a = _aggregate(ab)
        boot_simple.append(a["simple"])
        boot_dyn.append(a["dynamic"].reindex(agg["dynamic"].index).to_numpy())
    att["se"] = np.std(np.array(boot_att), axis=0, ddof=1)
    dyn = pd.DataFrame({"att": agg["dynamic"], "se": np.std(np.array(boot_dyn), axis=0, ddof=1)})
    dyn.index.name = "event_time"
    return {"att_gt": att, "simple": agg["simple"], "simple_se": float(np.std(boot_simple, ddof=1)),
            "dynamic": dyn}


def sun_abraham(df, y, unit, time, first_treat, leads: int, lags: int, ref: int = -1) -> pd.DataFrame:
    """Interaction-weighted event-study estimator of Sun and Abraham (2021).

    Estimates cohort-specific relative-time effects in one TWFE regression,
    using never-treated units as controls, then averages them with weights
    equal to each cohort's share among units observed at that relative time.
    Standard errors of the aggregates use the delta method with the clustered
    covariance matrix and treat the weights as fixed.
    """
    rel = np.where(df[first_treat] > 0, df[time] - df[first_treat], np.nan)
    cols, meta = {}, []
    for g in sorted(c for c in df[first_treat].unique() if c > 0):
        for k in range(-leads, lags + 1):
            if k == ref:
                continue
            name = f"g{g}_e{k}"
            col = ((df[first_treat] == g) & (rel == k)).astype(float)
            if col.sum() > 0:
                cols[name] = col
                meta.append((name, g, k, int(col.sum())))
    D = pd.DataFrame(cols, index=df.index)
    data = pd.concat([df[[unit, time, y]], D], axis=1).set_index([unit, time])
    fit = PanelOLS(data[y], data[list(D.columns)], entity_effects=True, time_effects=True,
                   drop_absorbed=True).fit(cov_type="clustered", cluster_entity=True)
    meta = pd.DataFrame(meta, columns=["name", "group", "e", "n"])
    meta = meta[meta["name"].isin(fit.params.index)]
    rows = []
    for k, m in meta.groupby("e"):
        w = (m["n"] / m["n"].sum()).to_numpy()
        b = fit.params[m["name"]].to_numpy()
        V = fit.cov.loc[m["name"], m["name"]].to_numpy()
        rows.append((k, float(w @ b), float(np.sqrt(w @ V @ w))))
    out = pd.DataFrame(rows, columns=["event_time", "att", "se"]).set_index("event_time")
    out.loc[ref] = [0.0, 0.0]
    return out.sort_index()
