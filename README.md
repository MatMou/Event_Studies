# Event Studies in Finance and Economics

[![Deploy](https://github.com/MatMou/Event_Studies/actions/workflows/deploy.yml/badge.svg)](https://github.com/MatMou/Event_Studies/actions/workflows/deploy.yml)
[![Tests](https://github.com/MatMou/Event_Studies/actions/workflows/tests.yml/badge.svg)](https://github.com/MatMou/Event_Studies/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Live site:** https://matmou.github.io/Event_Studies

A graduate course on event-study methodology, built on real data and a tested Python toolkit. Fourteen sessions cover research design, normal-return models, aggregation, parametric and nonparametric inference (with a simulation laboratory on size and power), cross-sectional analysis, long-horizon methods, GARCH models with event dummies, intraday and multi-market studies, anticipation and selection, difference-in-differences, fixed-income event studies, and a capstone.

## Sessions

| # | Session | Application |
|---|---|---|
| 1 | Foundations and research design | Apple results, Feb 2024 |
| 2 | Normal-return models and estimation design | S&P 100 earnings, 2016-2025; Nikkei |
| 3 | Building a sample and aggregating abnormal returns | 3,800 earnings announcements |
| 4 | Parametric tests | earnings; April 2025 tariff announcement |
| 5 | Nonparametric tests | earnings; April 2025 tariff announcement |
| 6 | Size and power: a simulation laboratory | pseudo-events from S&P 100 returns |
| 7 | Cross-sectional analysis | earnings response coefficient |
| 8 | Long-horizon event studies | post-earnings-announcement drift |
| 9 | One asset, many events: dummy regressions and GARCH | 97 FOMC statements and the S&P 500 |
| 10 | Timing: intraday data and events across markets | FOMC intraday; tariff announcement in five markets |
| 11 | Anticipation, confounding events and selection | leakage tests; conditional event studies |
| 12 | Difference-in-differences and two-way fixed effects | minimum wages (staggered); tariff exposure |
| 13 | Fixed income and credit | US downgrades; ICE BofA spreads; FOMC volatility |
| 14 | Capstone | public release of ChatGPT |

## Repository structure

```
Event_Studies/
├── myst.yml                  # site configuration and table of contents (MyST / Jupyter Book 2)
├── intro.md, syllabus.md     # landing page and syllabus
├── appendix/                 # toolkit reference, data sources, reporting checklist
├── references.bib            # bibliography (DOIs checked against Crossref)
├── eventstudy/               # the course toolkit (plain functions, no classes)
├── tests/                    # unit tests for the toolkit
├── src/                      # plain-text sources of the session notebooks
├── sessions/                 # executed notebooks (generated from src/)
├── scripts/
│   ├── build_data.py         # downloads every dataset into data/cache
│   └── build_notebooks.py    # converts src/*.nb into executed notebooks
├── data/
│   ├── events/               # committed, hand-curated event lists with sources
│   └── cache/                # downloaded data (git-ignored)
└── .github/workflows/        # site deployment; tests and full notebook execution
```

## Getting started

```bash
git clone https://github.com/MatMou/Event_Studies.git
cd Event_Studies
pip install -r requirements.txt
pytest tests                          # about 15 seconds
python scripts/build_data.py          # about 10 minutes
python scripts/build_notebooks.py     # executes all sessions (Session 6 runs its simulations once, about 6 minutes)
```

To edit a session, change its source in `src/` and rebuild it, for example `python scripts/build_notebooks.py 07`. Cells are separated by `#%% md` and `#%% code` lines.

To preview the site locally: `npm install -g mystmd` and `myst start`.

## Data

Market data from Yahoo Finance and ICE BofA indices on FRED cannot be redistributed, so the repository contains only the code that downloads them and the hand-curated event lists. Every download is truncated at a fixed snapshot date. See `appendix/data.md`.

## Part of OpenModules

This course is part of the [OpenModules](https://matmou.github.io/OpenModules) open courseware initiative at The Hague University of Applied Sciences.

## License

MIT © 2026 Mathis Mourey
