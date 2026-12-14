# Appendix C. Reporting checklist

A complete event study reports the following. The checklist draws on {cite:t}`MacKinlay1997`, {cite:t}`McWilliamsSiegel1997` and {cite:t}`KothariWarner2007`.

## Design (stated before the results)

- [ ] Research question and hypotheses, with the expected sign.
- [ ] Definition of the event and the source of event dates and times.
- [ ] Rule for event day zero (release time, trading calendar, time zone).
- [ ] Estimation window, gap and event windows; the primary window.
- [ ] Normal-return model and market proxy (total return, matching the stock returns).
- [ ] Primary test statistic and why its assumptions fit the sample (clustering, event-induced variance, sample size).

## Sample

- [ ] Screening table: observations at each step and the reason for each exclusion.
- [ ] Point-in-time universe, or a discussion of survivorship.
- [ ] Characteristics measured before the event.
- [ ] Distribution of events over calendar time; degree of clustering.
- [ ] Screen for confounding events; results with and without flagged events.

## Results

- [ ] AAR and CAAR by day with standard errors; the standard figure (CAAR with band, AAR bars, distribution of CARs).
- [ ] Descriptive statistics of CARs: mean, median, standard deviation, share positive, extremes.
- [ ] At least one parametric and one nonparametric test, for the primary and a secondary window.
- [ ] For cross-sectional regressions: standard errors clustered by event date and firm, specification checks, influential observations.
- [ ] For long horizons: BHARs with skewness-adjusted tests and calendar-time portfolio alphas.

## Robustness and limitations

- [ ] Alternative windows, normal-return models and estimation windows.
- [ ] Leave-one-out or other influence checks for small samples.
- [ ] Placebo dates when events share a calendar date.
- [ ] Multiplicity: the number of windows and tests examined.
- [ ] Limitations: anticipation, confounders, selection, power.

## Reproducibility

- [ ] Code and event lists available; data sources and retrieval dates documented.
