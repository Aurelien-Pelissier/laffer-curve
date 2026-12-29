# What can a 36% to 37% tax increase finance?

A greater investment share raises gross receipts in this model. After costs, there is no presumption of a net fiscal gain. The response depends strongly on productivity, the delay before capital becomes usable and the treatment of shortfalls.

![Simulated spending scenarios](../results/targeted/figures/spending.png)

[Vector figure](../results/targeted/figures/spending.pdf) · [Scenario estimates](../results/targeted/spending/all_draws.csv) · [Break-even estimates](../results/targeted/spending/all_draws_break_even.csv) · [Signed rule](../results/targeted/spending/all_draws_signed_rule.csv)

## Immediate installation with calibrated productivity

GDP is the change in cumulative real output as a percentage of cumulative baseline GDP. Gross and net are discounted changes from the unchanged 36% tax path, expressed as percentages of year-0 GDP. Net subtracts new investment costs. The peak is the rate maximizing gross discounted receipts across the tax grid for each draw. Entries give medians except for coverage and the payback frequencies. The first year of payback is conditional on ever paying back by H. A dash indicates an undefined statistic.

| Through year H | Invested | GDP | Gross | Net | Ever paid back | Median first year | Covered at H | Peak |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 0% | −2.09 | 1.38 | 1.38 | — | — | — | 46.5% |
| 5 | 25% | −2.00 | 1.56 | 1.15 | 0% | — | 0% | 47.5% |
| 5 | 50% | −1.89 | 1.79 | 0.88 | 0% | — | 0% | 48.5% |
| 5 | 75% | −1.77 | 2.03 | 0.50 | 0% | — | 0% | 49.0% |
| 5 | 100% | −1.63 | 2.32 | 0.00 | 0% | — | 0% | 49.5% |
| 10 | 0% | −2.57 | 0.80 | 0.80 | — | — | — | 39.0% |
| 10 | 25% | −2.49 | 1.06 | 0.66 | 27.3% | 8 | 27.3% | 40.0% |
| 10 | 50% | −2.40 | 1.41 | 0.50 | 22.6% | 8 | 22.6% | 41.0% |
| 10 | 75% | −2.27 | 1.85 | 0.31 | 17.4% | 8 | 17.4% | 41.5% |
| 10 | 100% | −2.11 | 2.43 | −0.02 | 12.2% | 8 | 12.2% | 42.5% |
| 30 | 0% | −2.64 | 0.69 | 0.69 | — | — | — | 37.5% |
| 30 | 25% | −2.56 | 1.33 | 0.63 | 50.8% | 10 | 47.0% | 38.5% |
| 30 | 50% | −2.45 | 2.23 | 0.53 | 49.2% | 11 | 44.4% | 39.0% |
| 30 | 75% | −2.23 | 3.59 | 0.31 | 45.3% | 12 | 39.6% | 39.5% |
| 30 | 100% | −1.91 | 5.72 | −0.44 | 29.2% | 12 | 23.2% | 39.5% |

**Payback uses a second comparison.** Relative to the *same* increase to 37% without reinvestment, count only additional tax collected because of investment. Discount these receipts and outlays to year 0. Count the first year cumulative induced receipts cover cumulative costs after positive spending. Further spending can subsequently reverse coverage. Both frequencies condition on any spending by H. All 4,096 calibrated draws invest at a positive share. A median year of 12 among the 1,195 draws that pay back at full reinvestment does not imply that the typical investment pays back within 30 years.

At full immediate reinvestment the median paired induced receipts through year 30 are **4.17% of initial GDP**, with a 5th–95th percentile range of 0.00 to 60.15. Net of incremental costs this becomes **−1.75%** [−11.34, 2.01]. Medians of paired changes can differ from differences of medians. Gross receipts relative to unchanged taxes span −8.52 to 67.02, GDP changes span −4.05% to +8.11% and the peak spans 25% to 80% with 6.7% of draws at the ceiling. The upper tails depend on feedback and the parameter bounds. The model omits effects on welfare beyond output and revenues.

## Productivity and timing

The elasticity of output with respect to the public capital stock is denoted by η. Under full reinvestment with immediate installation, the following fixed values hold the underlying tax responses constant.

| η | GDP through year 30 | Gross | Net | Covered at year 30 |
|---:|---:|---:|---:|---:|
| 0 | −2.64 | 0.69 | −1.94 | 0% |
| 0.05 | −2.54 | 1.61 | −1.56 | 0% |
| 0.15 | −1.93 | 5.66 | −0.51 | 36.2% |
| 0.25 | 2.61 | 32.41 | 0.00 | 42.8% |

A separate calculation finds the smallest η that restores **cumulative output** to the unchanged-tax path. This threshold differs from fiscal payback. Among 4,086 draws with a year-30 cumulative loss at zero productivity, 2,565 have a positive crossing by η = 0.25 at full immediate investment. Retaining all 4,086 in the denominator gives a median threshold of **0.217**. Restricting the sample to the 2,565 crossings would give 0.175. The calibrated median of η is 0.159. At the draw-specific calibration, 30.6% of the 4,086 losses are offset. This drops to 18.5% with a two-year delay and 8.2% with five years. With either delay, fewer than half cross even at 0.25. The same is true for every smaller investment share. Unresolved medians are left blank.

At full reinvestment, waiting five years cuts median induced receipts to 1.70% of initial GDP. Only 20.3% of investing draws have ever paid back by year 30, and 17.0% are still covered then.

## Budget and computation

Run `python scripts/targeted_all_draws.py` from the repository root to evaluate the 225 cases using all 4,096 archived primary draws. For comparison, `python scripts/targeted_spending.py` repeats the exercise on the [900 draws](../results/targeted/spending/scenarios.csv) from the paper’s endogenous budget exercise (seed 314). At year 30, the smaller sample gives median gross receipts of 0.31 and 4.63 without and with full immediate reinvestment, and 24.0% cost coverage with full reinvestment. The no-investment peak is 37% on those draws, 37.5% on all draws and 38% on the separate main horizon subsample of 2,000 draws (seed 142). All calculations use calendar years 0 through H inclusive, baseline output B(t) = exp(0.015 t), discount factor 0.96 and a grid from 5% to 80% in half-point steps.

- For a candidate permanent tax burden τ and share s, additional real outlays are I(t) = s × max[τ Y(t) − 0.36 B(t), 0]. Outlays are paid at t. During shortfalls existing investment is protected. With s = 1, all positive increments are spent and negative increments remain, so net resources relative to the unchanged path cannot be positive. This accounting property is important when interpreting the figure.
- Additional usable capital A(t) equals 0.95 A(t−1) + I(t−d), with zero prehistory and delay d of 0, 2 or 5 years. The starting baseline capital ratio k is the paper's investment share (about 3.24%) divided by 1 − 0.95 exp(−0.015). Capital under construction does not depreciate.
- Log output relative to trend equals the negative of the paper's quadratic distortion change times the draw's four-factor tax kernel, plus η log[1 + A(t)/(k B(t))]. Log changes are capped at ±3. The immediate budget is solved simultaneously each year to a tolerance of 1e−11 in the output ratio. The calibrated η is the same draw's year-5 investment response divided by the paper's five-year log stock change, clipped to [0, 0.25].
- The original endogenous-budget rule permits baseline investment cuts during shortfalls. Repeating it with 80 and 160 iterations gives matching output paths within numerical tolerance. Under that signed rule, full immediate reinvestment gives median gross receipts of 4.66 and net resources of 0.00 through year 30. The choice of rule matters.
- In the CSV, `gdp_cumulative` and `gdp_vs_no_reinvest` scale summed real output changes by initial GDP. `gdp_pct_of_trend` uses cumulative baseline GDP. All `pv_` amounts use initial GDP. Suffixes `q05`, `median` and `q95` summarize draws. Probabilities are fractions. Break-even searches use 19 bisections over [0, 0.25] and count draws already at or above baseline separately.
