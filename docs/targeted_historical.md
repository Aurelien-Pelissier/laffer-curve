# Historical tax receipts in years 0–1 and 2–10

The historical estimates suggest a smaller average annual return after year one. The magnitude and precision depend on which reforms have ten years of follow-up, which forecasts are available, and which controls enter the regression. The estimates do not establish that revenue losses cancel the early gains.

## Reproduce

Run from the replication root using the tested Python environment and the archived data and benchmark results.

```sh
python scripts/targeted_historical.py
python -m pytest -q tests/test_targeted_historical.py
```

The script reads the processed panels, the AFG components, the IMF consolidation workbook, and IMF WEO vintages from the archive. It verifies the original estimates against `results/jpube_phase1_attenuation.json` and `results/jpube_final_foresight.json`. It writes only to `results/targeted/historical/`. BLAS uses one thread. The country bootstrap uses 9,999 Webb six-point draws with seed 20261229.

## Paired estimates

A shock is a legislated tax increase equal to 1% of pre-reform GDP. Entries are annual log responses of real tax receipts per capita multiplied by 100. The final two columns give two-sided tests that the late and early means are equal. Every row uses identical observations at all eleven horizons.

| Tax shocks and controls | Country-years | Early | Late | Late − early | Webb p | CR2 p |
|---|---:|---:|---:|---:|---:|---:|
| AFG, full historical sample | 496 | 1.19 | 0.13 | −1.06 | .111 | .140 |
| AFG, forecast sample, base controls | 304 | 0.78 | −0.51 | −1.29 | .163 | .196 |
| AFG, forecast sample, original forecast timing | 304 | 1.02 | −0.62 | −1.64 | .076 | .127 |
| AFG, strict sample, base controls | 291 | 0.83 | −0.74 | −1.57 | .156 | .193 |
| AFG, strict sample, pre-announcement WEO | 291 | 1.09 | −1.00 | −2.09 | .063 | .115 |
| AFG, strict sample, pre-announcement WEO and fiscal stress | 291 | 0.82 | −1.36 | −2.18 | .030 | .070 |
| IMF, same strict 16-country sample, WEO from t−1 | 291 | 1.33 | −0.77 | −2.11 | .023 | .072 |
| IMF, same strict 16-country sample, AFG calendar proxy | 291 | 0.97 | −0.99 | −1.96 | .027 | .074 |
| IMF, 17 countries, native controls, WEO from t−1 | 323 | 1.34 | 0.50 | −0.83 | .359 | .385 |

On the strict AFG sample the 90% Webb interval for the difference is [−3.81, −0.33]. The small-sample CR2 interval is [−4.29, 0.11] with 7.26 effective degrees of freedom. The late return alone has a 90% Webb interval of [−3.16, 1.22]. A decline is plausible while the sign of the later return remains uncertain. Equal-weight annual means give 1.08 and −1.06 (difference −2.14, Webb p = .063, CR2 p = .114). Discounted level responses yield 1.12 and −1.21 (difference −2.33, Webb p = .077, CR2 p = .131).

## What changes the estimates?

- **Horizon composition and breaks.** With the original horizon-specific break controls, AFG log totals through years one and ten are 1.96 and 0.29 as the sample shrinks from 576 to 496 rows. Fixing the sample alone gives 2.16 and 2.23. Applying the common full-window break controls gives 2.35 and 3.38, as in Supplementary Table S5. The corresponding level totals rise from 2.41 to 2.89. Later gains can raise cumulative receipts while reducing the annual mean.
- **Forecast coverage.** The full fixed panel covers 1979–2009, with outcomes observed through 2019. Forecast matching leaves 1991–2009, reducing the 384 rows with short-run forecasts to 304 with full follow-up. The predicted late mean moves below zero even before adding forecasts. The strict screen then removes 13 rows, all with nonzero tax shocks, leaving 78 nonzero shocks. Its fixed sample is unbalanced across countries.
- **Forecast controls.** In the same 291 rows the pre-announcement controls change the early mean by +0.26 and the late mean by −0.27. They change the contrast by −0.52, with a paired 90% interval of [−1.16, 0.12]. The change from adding forecasts is itself imprecise.
- **Country influence.** Omitting one country at a time from the strict AFG regression leaves every early mean positive and every late mean negative. The estimated difference ranges from −2.99 without Italy to −1.24 without Germany. These ranges describe sensitivity to individual countries.
- **IMF composition.** For 304 observations with t−1 WEO controls, the IMF gap is −1.62 under matched controls and −1.51 under the shorter native control list. The common outcomes, shocks and overlapping controls agree exactly. Adding the Netherlands with the same native controls gives −0.83 on 323 observations. Country coverage accounts for more of this particular change than switching controls.

## Timing and inference

The strict AFG specification uses the earliest nonzero announced tax leg in the preceding five years for a previously announced component. For other rows it uses year t. It requires forecasts from the year immediately before this date for GDP growth in t and t+1, inflation in t, and the current account balance relative to GDP in t. All retained forecasts are autumn vintages. Among the 291 rows, 52 require an earlier vintage than t−1. Nine of the excluded 13 lack a forecast for t at the required origin, three lack the exact t+1 target, and one has an imputed announcement date. The original S7 implementation permits a later origin or a capped forecast target. Its results are shown separately.

Announcement timing is measured at annual frequency and mixed plans use the earliest observed leg. The usual implementation-date controls remain in the regression. Only the added WEO forecasts are required to predate the announcement. This exercise cannot remove all foresight or selection concerns. The IMF series has no comparable announcement calendar. Its own forecasts precede implementation. The AFG calendar applied to IMF shocks is a sensitivity check only. The panels overlap and do not supply independent replications.

For each implementation year t, compute the eleven responses at horizons h = 0 through 10 relative to t−1. The primary measure is 100 times the change in log real receipts per capita with weights `(0.96 × exp(0.015))^h`. The level measure uses 100 times the proportional change with weights `0.96^h`. Each window divides by the sum of weights within that window. Equal weights give arithmetic means. The direct outcome is the years 2–10 mean minus the years 0–1 mean. The archived change from the years 0–1 mean to the overlapping years 0–10 mean equals this difference times the later window's share of all weights.

Regress each outcome on the same tax and spending shocks, country and implementation-year fixed effects, panel-specific baseline controls, and the Ireland and Germany break indicators over t−1 to t+10. The paired contrast preserves covariance between windows. The script checks the equality of estimated differences and both unrestricted and null-restricted observation scores, and verifies the log coefficients by separate least squares with explicit fixed effects.

Webb intervals are pointwise 90% unrestricted country-score percentiles. Webb p-values use null-restricted studentized country scores. The two procedures need not invert each other. CR2 uses a Satterthwaite degrees-of-freedom correction. Driscoll–Kraay diagnostics use bandwidth 11 and normal reference probabilities. Their precision is unreliable with only 19 implementation years in the forecast samples. Model comparisons are exploratory and use no multiple-testing correction.

## Result files

- `estimates.csv` contains paired results for each panel, sample, control set and weighting scheme. The main row is `afg_aug,strict,preann,log_discounted`.
- `controls.csv` compares specifications with their own same-sample base model. It uses the same country multipliers on the difference between model scores.
- `paths.csv` gives horizon-specific log estimates and counts under varying and constant samples, always using horizon-specific break controls. The common full-window controls are used in `estimates.csv`.
- `samples.csv` and `forecast_audit.csv` record included country-years, tax shocks, announcement timing, forecast availability and sample flags.
- `leave_one_out.csv` reports the discounted log coefficients after dropping each country in turn.
- `checks.json` records benchmark comparisons, seed, draw count and the cross-panel input check.
