# Appendix A. The `eventstudy` toolkit

The toolkit is a small Python package in the folder `eventstudy/`. It contains only functions (no classes), operating on pandas and NumPy objects, so that every computation can be followed line by line.

## Modules and main functions

| Module | Function | Purpose |
|---|---|---|
| `data` | `load_returns`, `load_prices` | daily total returns and prices from Yahoo Finance, cached and truncated at `SNAPSHOT_END` |
| | `load_ff_factors` | daily Fama-French five factors and momentum; `mkt` is the CRSP value-weighted total market return |
| | `load_fred` | daily FRED series (Treasury yields, ICE BofA spreads, VIX) |
| | `load_earnings_dates`, `load_shares_outstanding`, `load_splits` | earnings calendar with release times and consensus; share counts; splits |
| | `load_intraday`, `load_mpdta`, `load_event_file` | 5-minute bars; the Callaway-Sant'Anna dataset; committed event lists |
| `samples` | `earnings_sample` | the course's earnings sample with timing, surprise, size and a screening log |
| `timing` | `event_day` | maps release time stamps to event day zero (after the close and on closed days, the next session) |
| `models` | `run_event_study` | estimates a normal-return model for every event and returns abnormal returns, their covariance matrices and estimation residuals |
| | `car`, `aar`, `ar_long`, `subset` | CARs with full prediction-error variances; AAR/CAAR; long format; subsamples |
| | `scholes_williams_beta`, `dimson_beta` | betas for non-synchronous trading |
| `inference` | `cross_sectional_t`, `patell`, `bmp`, `kolari_pynnonen_bmp`, `crude_dependence`, `date_clustered_t` | parametric tests |
| | `sign_test`, `generalized_sign`, `corrado_rank`, `grank` | nonparametric tests |
| | `test_table` | runs several tests on one window |
| `longrun` | `long_horizon_returns`, `skewness_adjusted_t`, `bootstrap_skewness_adjusted`, `calendar_time_portfolio`, `factor_regression` | long-horizon methods |
| `volatility` | `garchx_fit`, `summary_table` | GARCH(1,1) with event dummies in the mean and variance, quasi-maximum likelihood with robust standard errors |
| `did` | `twfe`, `event_study_twfe`, `callaway_santanna`, `sun_abraham` | difference-in-differences |
| `simulate` | `prepare_panel`, `rejection_rates` | Brown-Warner simulations of size and power |
| `plotting` | `set_style`, `plot_caar`, `four_panel` | figures |

Normal-return models available in `run_event_study`: `constant_mean`, `market_adjusted`, `market`, `capm`, `ff3`, `carhart`, `ff5`, and `custom` with any list of factor columns.

## A minimal example

```python
import eventstudy as es
from eventstudy import data, samples, inference

ev, screening = samples.earnings_sample("2016-01-01", "2025-12-31")
res = es.run_event_study(ev, data.load_returns(ev["ticker"].unique()), data.load_ff_factors(),
                         model="market", estimation_window=(-260, -11), event_window=(-10, 20))
inference.test_table(res, (0, 1))
```

## Validation

The unit tests in `tests/test_toolkit.py` check the toolkit against known results. Run them with `pytest tests`.

| Test | What it verifies |
|---|---|
| prediction-error variance | the covariance matrix of abnormal returns equals the formula of Campbell, Lo and MacKinlay (1997) |
| standardized CAR | under the null, the variance of the standardized CAR matches that of a Student $t$ variable |
| dummy regression | one dummy per event day reproduces the two-step abnormal returns exactly (Karafiath, 1988) |
| event-day alignment | after-close, before-open, intraday and weekend releases are mapped to the correct session |
| size on simulated data | the main tests reject close to 5% under the null with independent events |
| common event day | the cross-sectional $t$ over-rejects and the crude dependence adjustment does not |
| skewness-adjusted $t$ | matches the formula of Lyon, Barber and Tsai (1999) |
| BHAR | equals zero when the firm's return equals the benchmark |
| GARCH-X | matches the `arch` package without dummies, and recovers a known variance shift |
| TWFE | equals the difference of means in a 2x2 design |
| Callaway-Sant'Anna | reproduces the group-time effects published with the R package `did` on `mpdta` |
