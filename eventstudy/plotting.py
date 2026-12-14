"""Figures in a consistent style.

Colours come from the Okabe-Ito palette, which remains distinguishable for
readers with colour-vision deficiencies.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .models import aar, car

PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
BLUE, ORANGE, GREEN, PINK, AMBER, SKY = PALETTE[:6]


def set_style():
    """Matplotlib defaults used in every notebook."""
    plt.rcParams.update({
        "figure.figsize": (9, 4.8), "figure.dpi": 110, "savefig.dpi": 150,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.alpha": 0.25, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.labelsize": 11, "legend.frameon": False, "font.size": 10,
        "axes.prop_cycle": plt.cycler(color=PALETTE),
    })


def mark_event(ax, x=0, label="Event day"):
    ax.axvline(x, color="0.3", lw=1, ls="--", label=label)
    ax.axhline(0, color="0.5", lw=0.8)


def plot_caar(res, ax=None, label=None, color=BLUE, band: bool = True, scale: float = 100):
    """CAAR path with a pointwise 95% band from the cross-sectional SE of the CARs."""
    ax = ax or plt.gca()
    taus = res["taus_evt"]
    cum = np.nancumsum(res["ar"], axis=1)
    mean = np.nanmean(cum, axis=0)
    se = np.nanstd(cum, axis=0, ddof=1) / np.sqrt(np.sum(~np.isnan(cum), axis=0))
    ax.plot(taus, mean * scale, marker="o", ms=3, color=color, label=label)
    if band:
        ax.fill_between(taus, (mean - 1.96 * se) * scale, (mean + 1.96 * se) * scale, color=color, alpha=0.15)
    mark_event(ax, label=None)
    ax.set_xlabel("Event day τ")
    ax.set_ylabel("CAAR (%)")
    return ax


def four_panel(res, window, title: str = "", scale: float = 100):
    """CAAR with 95% band, AAR bars, individual CAR paths and the CAR distribution."""
    a = aar(res)
    c = car(res, window)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    plot_caar(res, axes[0, 0])
    axes[0, 0].set_title("A. Cumulative average abnormal return")
    ax = axes[0, 1]
    ax.bar(a.index, a["aar"] * scale, color=[ORANGE if v > 0 else BLUE for v in a["aar"]])
    ax.errorbar(a.index, a["aar"] * scale, yerr=1.96 * a["se_cs"] * scale, fmt="none", ecolor="0.3", lw=0.8)
    mark_event(ax, label=None)
    ax.set(title="B. Average abnormal return (±1.96 SE)", xlabel="Event day τ", ylabel="AAR (%)")
    ax = axes[1, 0]
    cum = np.cumsum(res["ar"], axis=1) * scale
    for row in cum[: min(len(cum), 300)]:
        ax.plot(res["taus_evt"], row, color="0.6", lw=0.5, alpha=0.4)
    ax.plot(res["taus_evt"], np.nanmedian(cum, axis=0), color=ORANGE, lw=2, label="Median")
    ax.plot(res["taus_evt"], np.nanmean(cum, axis=0), color=BLUE, lw=2, label="Mean")
    mark_event(ax, label=None)
    ax.legend()
    ax.set(title="C. Individual CAR paths", xlabel="Event day τ", ylabel="CAR (%)")
    ax = axes[1, 1]
    ax.hist(c["car"] * scale, bins=min(50, max(10, len(c) // 5)), color=SKY, edgecolor="white")
    ax.axvline(c["car"].mean() * scale, color=BLUE, lw=2, label=f"Mean {c['car'].mean() * scale:.2f}%")
    ax.axvline(c["car"].median() * scale, color=ORANGE, lw=2, ls="--", label=f"Median {c['car'].median() * scale:.2f}%")
    ax.legend()
    ax.set(title=f"D. Distribution of CAR{window}", xlabel="CAR (%)", ylabel="Events")
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig
