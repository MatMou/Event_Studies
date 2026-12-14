# Event Studies in Finance and Economics

*Mathis Mourey, The Hague University of Applied Sciences*

An event study measures how the value of an asset changes when news about it reaches the market. Since {cite:t}`FamaFisherJensenRoll1969` and {cite:t}`BallBrown1968`, the method has become one of the most widely used tools of empirical finance, accounting, economics and law: it is used to value mergers, test market efficiency, measure the effect of regulation and monetary policy, and quantify damages in securities litigation.

This course teaches the method from first principles to current practice. It is built around three commitments.

1. **Real data, honestly analysed.** Every session works with actual market data: almost 4,000 earnings announcements of S&P 100 firms with exact release times, every FOMC statement since 2015, US sovereign downgrades, credit-spread indices, intraday prices, and a published staggered-adoption dataset. Results are reported as they come out, including null results.
2. **Methods checked by simulation and tests.** Claims about which test statistic can be trusted are verified in a simulation laboratory built on real returns (Session 6), and the course toolkit is covered by unit tests against textbook formulas, independent implementations and published results.
3. **Reproducibility.** All computations use a small, documented Python package of plain functions, `eventstudy`, which every notebook imports. Data are downloaded from their public sources by code in the repository.

## How the course is organized

| Part | Sessions |
|---|---|
| I. Foundations | 1. Foundations and research design · 2. Normal-return models · 3. Samples and aggregation |
| II. Statistical inference | 4. Parametric tests · 5. Nonparametric tests · 6. Size and power: a simulation laboratory |
| III. Explaining and extending | 7. Cross-sectional analysis · 8. Long-horizon studies · 9. One asset, many events: GARCH · 10. Timing, intraday and multi-market studies · 11. Anticipation, confounding and selection |
| IV. Other outcomes and counterfactuals | 12. Difference-in-differences · 13. Fixed income and credit |
| V. Capstone | 14. The public release of ChatGPT |

The [syllabus](syllabus.md) gives the learning outcomes, prerequisites and a suggested schedule. Each session ends with exercises and worked solutions.

## Running the notebooks

The notebooks on this site are displayed with their outputs. To run them yourself:

```bash
git clone https://github.com/MatMou/Event_Studies.git
cd Event_Studies
python -m venv .venv && source .venv/bin/activate     # optional
pip install -r requirements.txt
python scripts/build_data.py      # downloads all data into data/cache (about 10 minutes)
jupyter lab                       # or open the notebooks in VS Code
```

On Google Colab, run the following in the first cell of a notebook, then run the notebook as usual:

```python
!git clone https://github.com/MatMou/Event_Studies.git
%cd Event_Studies
!pip install -q -r requirements.txt
```

Market data from Yahoo Finance and credit-spread indices from ICE BofA (via FRED) may not be redistributed, so they are not stored in the repository. See the [data appendix](appendix/data.md) for sources, snapshot dates and known limitations.

## Key references

{cite:t}`MacKinlay1997` and chapter 4 of {cite:t}`CampbellLoMacKinlay1997` remain the best introductions. {cite:t}`KothariWarner2007` and {cite:t}`Corrado2011` survey the econometrics; {cite:t}`BrownWarner1985` and {cite:t}`KolariPynnonen2010` are essential on inference; {cite:t}`RothSantAnnaBilinskiPoe2023` surveys modern difference-in-differences.

:::{note}
This course is part of the [OpenModules](https://matmou.github.io/OpenModules) open courseware initiative. Source code, notebooks and the toolkit are on [GitHub](https://github.com/MatMou/Event_Studies) under the MIT licence.
:::
