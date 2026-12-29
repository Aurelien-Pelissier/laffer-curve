# Expenditure composition at announcement

**Comparable cases are scarce.** Of 65 spells in which the paper groups consecutive years of implemented tax changes, 42 start with a new mixed consolidation announcement. Only 30 have the required forecasts, of which 10 include investment cuts. No cut in these 30 has a same-country comparison meeting the size and initial-condition checks below. Expanding to all announcement years gives a useful descriptive comparison, with substantial selection and overlapping response windows.

From the repository root, use the replication environment and run

```sh
python scripts/targeted_composition.py
python -m pytest -q tests/test_targeted_composition.py
```

This deterministic analysis uses the local AFG and IMF workbooks and `data/processed/causal_panel_16.csv`. It writes seven CSVs under `results/targeted/composition`.

## Which announcements qualify?

In the GDP worksheet of `afg2019/NewComponents1978-2014_final.xlsx`, we require the AFG **New Plan** flag and positive new tax increases and spending cuts, each above 0.000001 percentage point of GDP. Classification uses the announcement schedules alone.

Adding contemporaneous surprises to the entire forward schedule can count the same measure again. This gross measure gives 130 mixed country-years, including 10 without a new plan flag. We approximate new announcements separately for each component by

```text
news(t) = u(t) + sum of f1 through f5 at t
               − sum of f2 through f5 at t−1
```

Here f1 is the first forward year. The subtraction compares commitments for common target years in the workbook's GDP units. We exclude anticipated implementation due today. We assume an empty schedule before 1978. Revisions can reflect cancellations, timing changes or scaling. Two eligible observations have a discrepancy between due implementation and the prior schedule. The script checks that six spending components sum to the spending total.

Across 16 countries, 109 mixed announcements qualify. Of these, 32 include net investment cuts, including five appearing only in forward news. Another 37 show no net investment cut and rely on current cuts for more than half of total consolidation, counting tax rises in the denominator. Current spending includes consumption, salaries and transfers. The remaining 40 have no net cut and do not meet that majority threshold. Ten investment cuts also meet the majority threshold and stay in the investment group. A recorded zero can conceal offsetting measures. Twenty events have unclassified spending news. A further mixed announcement occurs within five years for 74 events. We never use subsequent announcements for selection or adjustment.

## Comparability and estimates

For 83 events the fall IMF WEO vintage in the prior year provides real GDP growth forecasts for the event year and next year, plus event-year inflation and current account to GDP. Among the 24 cuts, 17 have a same-country alternative, nine have one within 0.5 GDP points each on tax and spending news, and two also pass the economic checks. These require lagged real per-capita growth and forecast GDP growth within one percentage point each and lagged debt to GDP within 20 points. These diagnostics permit reuse. The regression uses all 46 events from the seven countries with both groups. Mean forecast growth is 2.09% for cuts versus 1.24% for comparisons. Mean event years are 1999.2 and 2005.9.

The table gives the adjusted **investment cut minus no recorded net cut** difference in 100 log points from the prior year to year +5. Intervals are pointwise 90% country-clustered CR2 intervals with Bell–McCaffrey degrees of freedom.

| Sample and controls | Events | Real GDP per capita | Real tax receipts per capita |
|---|---|---|---|
| Both groups within country | 80 | −1.34 [−3.97, 1.29] | −0.49 [−3.46, 2.47] |
| Forecast coverage, same controls | 46 | +1.90 [−0.14, 3.93] | +2.86 [−0.79, 6.51] |
| Forecast coverage, adding forecasts | 46 | +1.78 [−1.04, 4.59] | +2.96 [−0.15, 6.07] |

**The sign changes with sample selection before adding forecasts.** Even before announcement, the forecast-adjusted differences from year −4 to −2 are +2.12 and +2.41 log points. Adding both prior changes as controls gives +2.31 [−0.97, 5.58] and +3.29 [0.54, 6.05]. The main specification has just 4.26 effective degrees of freedom. We cannot isolate a causal effect of investment allocation or tax financing.

OLS controls include country and period effects (1978–89, 1990–99, 2000–07, 2008–14), new tax and spending amounts, prior scheduled totals, other and unclassified spending combined, and revised prior-year per-capita growth, debt, taxes and primary balance, the latter three relative to GDP. Regressions exclude windows spanning the German 1991 or Irish 2015 breaks from year −4 through +5. Among no-cut events the secondary comparison of current-led versus other consolidations drops the combined residual spending control. Its forecast-adjusted year +5 differences are +0.72 and −0.68, with a prior output difference of −2.48.

## Output guide

- `audit.csv`, `selection.csv` and `events.csv` give all 592 country-years, selection counts and the 109 eligible events.
- `support.csv`, `balance.csv` and `group_means.csv` give overlap diagnostics, unadjusted standardized differences and available-case means before break exclusions.
- `contrasts.csv` includes event-year and year +1 responses, pre-announcement comparisons, leave-one-country-out ranges and checks for immediate timing, current-led classification, prior trends and removal of schedule gaps or cuts below 0.05 GDP points.
