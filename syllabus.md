# Syllabus

## Course description

A graduate course on the design, estimation and interpretation of event studies in finance and economics. Students learn to measure abnormal returns, to choose test statistics whose assumptions match their data, to explain variation in reactions across events, and to extend the method to long horizons, single assets, intraday data, other markets and other counterfactuals. The course combines econometric derivations with applications to real data in Python.

## Learning outcomes

On completion of the course, students are able to:

1. design an event study, including the event definition, the dating of event day zero, the estimation and event windows and the normal-return model, and justify each choice before seeing the results;
2. construct an event sample from public sources, document the screening steps, and recognize survivorship, look-ahead and selection biases;
3. derive and compute abnormal returns, their variances and the main parametric and nonparametric test statistics, and explain which assumptions each statistic relies on;
4. evaluate the size and power of tests by simulation and choose tests that are valid for a given sample, in particular when events cluster in calendar time or raise volatility;
5. estimate cross-sectional regressions of abnormal returns with appropriate standard errors and discuss their interpretation;
6. apply long-horizon, regression-based (GARCH), intraday, multi-market, difference-in-differences and fixed-income methods, and recognize their specific pitfalls;
7. report an event study transparently and reproducibly.

## Prerequisites

* Econometrics at the level of a first graduate or advanced undergraduate course: linear regression, hypothesis testing, maximum likelihood, heteroskedasticity- and cluster-robust standard errors.
* Basic finance: returns, the CAPM, market efficiency.
* Python with pandas and NumPy. Students new to Python should work through an introductory pandas tutorial before Session 1.

## Suggested schedule

The course is designed for fourteen weekly sessions of three hours: about one hour of lecture on the theory, one hour working through the notebook, and one hour on the exercises.

| Week | Session | Main application |
|---|---|---|
| 1 | Foundations and research design | Apple's results, February 2024 |
| 2 | Normal-return models and estimation design | S&P 100 earnings; Nikkei and non-synchronous trading |
| 3 | Building a sample and aggregating | 3,800 earnings announcements, 2016-2025 |
| 4 | Parametric tests | earnings; the April 2025 tariff announcement |
| 5 | Nonparametric tests | earnings; the April 2025 tariff announcement |
| 6 | Size and power: a simulation laboratory | pseudo-events drawn from S&P 100 returns |
| 7 | Cross-sectional analysis | the earnings response coefficient |
| 8 | Long-horizon event studies | post-earnings-announcement drift |
| 9 | One asset, many events: dummy regressions and GARCH | FOMC statements and the S&P 500 |
| 10 | Timing: intraday data and events across markets | FOMC intraday; the tariff announcement in five markets |
| 11 | Anticipation, confounding events and selection | leakage tests; conditional event studies |
| 12 | Difference-in-differences and two-way fixed effects | minimum wages (staggered); tariff exposure |
| 13 | Fixed income and credit | US downgrades; credit spreads; FOMC volatility |
| 14 | Capstone | the public release of ChatGPT |

## Assessment (suggested)

| Component | Weight | Description |
|---|---|---|
| Problem sets | 30% | four sets based on the session exercises |
| Replication | 20% | replicate one published event study (or a part of it) with the toolkit, and document every deviation |
| Research project | 50% | an original event study of the student's choice: a pre-registration note (week 8), a report following the reporting checklist, and the code |

## Software

All analyses use Python and the course toolkit `eventstudy` (see the [toolkit appendix](appendix/toolkit.md)). The toolkit is deliberately written as plain functions on pandas and NumPy objects, so that each step can be read, modified and tested.
