# Can short-run output responses predict years 6–10?

The four-factor memory model understates the point estimate of the output loss at all five held-out horizons in each panel. Its root mean squared error exceeds a forecast that holds the year-5 loss constant. The two panels share countries and the forecast errors are highly correlated. A joint test gives limited evidence for a common direction of bias. These data cannot establish that extrapolation is accurate.

Run `python scripts/targeted_validation.py` from the repository root. It reads the processed 16-country panel, the IMF workbook and the archived replication outputs, then writes to `results/targeted/validation/`. Run `python tests/test_targeted_validation.py -v` to check the calculations.

## Holdout design

The holdout is by response horizon. The same historical episodes can contribute to training and evaluation, and the sample of episodes changes with the horizon. This exercise does not measure real-time forecasting performance on new episodes.

The local projections (LPs) follow Table S17 for the full AFG and IMF OECD samples. Shock years are 1978–2014 and 1978–2019 respectively, with outcomes through 2019. A positive error means the LP estimates a larger loss than the forecast. Units are 100 times log GDP per capita per legislated tax increase of 1% of GDP.

- The main `memory` and `no_memory` fits use only years 0–5 for both the moments and their covariance. They estimate the pooled tax block of the paper's structural model by maximum a posteriori optimization. The 30 training moments comprise tax pass-through and four factors at six horizons. The code uses the paper's joint covariance, factor dynamics, independent coefficient priors, Beta priors for autoregression and convergence, and unrestricted signed latent tax path. Both signs of the observed tax path serve as initial values. Memory coefficients and persistence are omitted in the second model.
- These are restricted point estimates. They omit investment, tax-level interaction and country-relative likelihood terms. They re-estimate persistence and convergence using the training responses. The `_stage1` variants instead fix those two parameters per factor at the archived observational means, conditioning on that separate estimation. None of the fits use the causal posterior for prediction.
- Future realized tax pass-through is held at its fitted year-5 value. `memory_tax_h3_5` substitutes the fitted years 3–5 average. Factor losses are aggregated using the same mean capital share as the paper. GDP itself does not enter the structural fit. `memory_anchor` shifts the forecast to match the observed year-5 GDP loss, isolating later changes from an existing level mismatch.
- Comparators hold the observed year-5 loss constant, hold the years 3–5 average constant, or halve the year-5 loss over five years. `S17_scalar` is the earlier scalar saturation fit to GDP. `S17_upper` is the upper edge of the continuation envelope, which is a bound rather than a point forecast. The script checks the published scalar fit, observations, standard errors and upper edge against the archived S17 calculations.

## Correlated forecast errors

Each of the 16 country deletions is applied to both panels together. Every deletion recomputes the LPs, covariance weights, aggregation shares, structural fits, tax-path forecasts and benchmarks. For a vector of errors, the jackknife covariance is 15/16 times the sum of outer products of centered deletion estimates. This retains dependence between training and evaluation, across horizons and across overlapping panels. The paired analysis stacks all ten errors with equal weights for the mean.

The two-sided signed mean test uses a Student reference with 15 degrees of freedom. The joint zero-vector test uses a Hotelling approximation. With G countries and q errors, multiply the Wald statistic by (G − q)/(q(G − 1)) and compare with F(q, G − q). We also enumerate the 65,536 common country sign patterns on the centered jackknife contributions for a two-sided mean check and a one-sided maximum standardized error check. The latter addresses violations above the S17 ceiling, using the boundary of the null. These are approximate calibrations with only 16 clusters. Country clustering allows arbitrary within-country dependence but can miss common residual shocks. The joint covariance can be ill-conditioned, especially for ten errors. Treat the p-values as exploratory.

| Fit | AFG mean error | AFG RMSE | IMF mean error | IMF RMSE |
|---|---:|---:|---:|---:|
| Memory | 0.647 | 0.670 | 1.434 | 1.446 |
| No memory | 1.082 | 1.098 | 1.964 | 1.972 |
| Flat from year 5 | 0.337 | 0.380 | 0.460 | 0.492 |
| Five-year half-life | 0.692 | 0.714 | 1.102 | 1.157 |
| S17 scalar | 0.226 | 0.287 | 0.549 | 0.575 |

The paired memory mean error is 1.041 with 95% interval [−0.663, 2.744] and two-sided p = 0.213. The joint p-value is 0.373. Within-panel mean and joint p-values are 0.547 and 0.587 for AFG, 0.090 and 0.157 for IMF. For the IMF model without memory, the mean test gives p = 0.029 and the joint test gives p = 0.162. The paired difference in mean squared error between memory and flat persistence is 1.077 [−1.440, 3.594]. The ranking remains uncertain. Both panels exceed the S17 ceiling four times, with signed mean gaps of 0.208 and 0.072. The paired one-sided maximum test for the ceiling gives p = 0.463.

For the memory model, the one-sided maximum test gives p = 0.034 across both panels and p = 0.017 in IMF alone. This is evidence for a positive error at some horizon under that calibration. It does not establish a constant bias. When we anchor the model at the observed year-5 loss, the paired mean error falls to 0.471, the mean p-value rises to 0.527 and the maximum-test p-value rises to 0.253. Both anchored RMSEs (0.413 and 0.598) still exceed flat persistence. The main stress therefore includes some discrepancy already present at year 5.

## What would a persistent miss imply for year 30?

A legislated shock and a permanent rise in the tax share have different units. Suppose the response to a permanent one-percentage-point tax increase is missing an additive loss d from year 6 onward. By convolution, the missing loss after a historical shock at year h is d times fitted pass-through at year h − 6. We project the five holdout errors onto fitted pass-through in years 0–4, without an intercept. The entire mapping is repeated on each country deletion. This is a sensitivity assumption. The errors could instead arise from noise, the projected tax path or imperfect fit before year 6.

The pooled estimate of d is 2.101 [−1.197, 5.398]. The script applies a fixed scenario to each of the original 2,000 primary posterior draws, using seed 142 and the same debt/transfer policy, discounting, grid and fiscal derivative at a 36% tax share. To avoid altering already fitted horizons, only years 11–30 change. The fading case multiplies d by a five-year half-life factor measured from year 10. The unadjusted surface is checked against the archived paper. The IMF and paired rows use those samples to calibrate a stress applied to the same primary posterior.

| Assumed additional loss after year 10 | Median 30-year revenue peak | Median marginal fiscal return at 36% | Draws with positive return |
|---|---:|---:|---:|
| None | 38.0% | 0.055 | 57.7% |
| Paired, fading | 33.5% | −0.090 | 37.6% |
| Paired, half amplitude | 32.0% | −0.153 | 29.0% |
| Paired, persistent after anchoring at year 5 | 32.25% | −0.137 | 31.6% |
| Paired, persistent | 27.5% | −0.362 | 10.9% |
| AFG, persistent | 30.5% | −0.216 | 21.8% |
| IMF, persistent | 24.5% | −0.501 | 4.3% |

The sign of the median fiscal return at 36% is sensitive to this choice. Applying the two endpoints of the pooled 95% interval as separate persistent stresses gives median peaks of 49.0% and 17.0%. These are scenario outcomes. They do not constitute a confidence interval for the peak or a posterior update. All draw summaries condition on the imposed shift. The additional `short_fit` calculations apply the adjustment directly from year 6 to the training-only point fits using a linear distortion. Their draw fractions are single-fit indicators.

## Output guide

| File | Contents |
|---|---|
| `refits.json` | Full and delete-one LP estimates, fitted parameters, tax paths and unit kernels |
| `predictions.csv` | Held-out LP estimates, forecasts and forecast errors by horizon |
| `tests.csv` | RMSE, MAE, mean and joint tests, sign checks and conditioning diagnostics |
| `error_covariance.csv` | Full forecast-error covariance matrices, including cross-panel blocks |
| `comparisons.csv` | Paired differences in mean squared error against each simpler forecast |
| `bias_shifts.csv` | Estimated additional unit-step losses, jackknife uncertainty and exposure diagnostics |
| `scenarios_30y.csv` | Peaks and marginal fiscal returns under each conditional stress, with rates in fractions |
