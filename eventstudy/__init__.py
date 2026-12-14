"""eventstudy: the teaching toolkit of the course *Event Studies in Finance and Economics*.

The package is written as plain functions operating on pandas and NumPy
objects, so that every step can be read and reproduced line by line.

Modules
-------
data        downloads and caches all datasets used in the course
timing      maps announcement time stamps to event day zero
models      normal-return models and the event-study engine
inference   parametric and nonparametric test statistics
longrun     BHARs, skewness-adjusted tests, calendar-time portfolios
volatility  GARCH(1,1) with event dummies in the mean and variance equations
did         two-way fixed effects, Callaway-Sant'Anna, Sun-Abraham
simulate    Brown-Warner simulations of size and power
plotting    figures in a common style
"""

from . import data, did, inference, longrun, models, plotting, samples, simulate, timing, volatility  # noqa: F401
from .models import aar, ar_long, car, run_event_study, subset  # noqa: F401

__version__ = "2.0.0"
