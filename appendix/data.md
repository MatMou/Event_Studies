# Appendix B. Data sources, snapshot and known limitations

## Sources

| Data | Source | Used in | Redistribution |
|---|---|---|---|
| Daily prices and total returns of stocks, ETFs and indices | Yahoo Finance via `yfinance` | all sessions | not redistributed; downloaded at first use |
| Earnings calendar: release time stamps, EPS consensus and reported EPS | Yahoo Finance | 1-8, 11 | not redistributed |
| Shares outstanding and stock splits | Yahoo Finance | 3, 7, 8 | not redistributed |
| Five-minute intraday bars | Yahoo Finance (last 60 days only) | 10 | not redistributed |
| Fama-French factors (daily) | Kenneth R. French Data Library | all sessions | downloaded at first use; cite the library |
| Treasury yields, breakevens, TIPS yields, VIX | FRED, Federal Reserve Bank of St. Louis (H.15 and others) | 9, 13, 14 | public domain series |
| ICE BofA option-adjusted spread indices | FRED, licensed by ICE Data Indices | 13 | **not** redistributable; FRED provides only the last three years |
| County teen employment panel (`mpdta`) | R package `did` (Callaway and Sant'Anna) | 12 | downloaded from the package repository |
| S&P 100 constituents | Wikipedia, retrieved 13 December 2026 | 2-8, 11, 12 | committed (`data/events/sp100_universe.csv`) |
| FOMC statement dates and times | Federal Reserve Board meeting calendars | 9-11, 13 | committed (`data/events/fomc_announcements.csv`) |
| US sovereign downgrades; tariff announcement; capstone timeline | press releases and pool reports cited in each file | 4, 5, 10, 12-14 | committed |

## Snapshot

Every download is truncated at `SNAPSHOT_END = 2026-12-11` (in `eventstudy/data.py`), so re-running the notebooks uses the same sample. The published notebooks were executed with data downloaded on 13 December 2026. Yahoo occasionally revises historical records, so a fresh download can produce small differences in the last digits.

The intraday file is an exception: Yahoo keeps only about 60 days of five-minute bars, so a fresh download retrieves a different window. Session 10 detects the FOMC statements covered by whatever window is available; the text describes the statements of 28 October and 9 December 2026 covered by the published run.

## Known limitations and how the course handles them

* **Survivorship.** The firm universe consists of the S&P 100 members on the retrieval date. Sessions 3 and 8 discuss the consequences.
* **Share classes.** The index includes GOOGL and GOOG; only GOOGL is used.
* **Share counts.** Yahoo reports historical share counts as they were at the time while prices are restated for later splits; `samples.earnings_sample` multiplies prices by subsequent split ratios before computing market values. The share counts of a few firms (notably BNY) are wrong, so market values below USD 5 billion are set to missing.
* **EPS rounding.** Historical EPS and consensus figures are split-adjusted and rounded to cents, which makes surprises of heavily split stocks coarse in early years. The surprise is winsorized at 1% in each tail.
* **Fama-French factors** are updated monthly with a lag; the published run uses factors up to 30 October 2026.
* **Getty Images** (capstone) has no returns in its estimation window and is dropped by the event study, with the reason recorded.
