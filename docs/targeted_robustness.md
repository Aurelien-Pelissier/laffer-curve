# Which horizon comparisons survive a change of model?

Across all five core models the marginal fiscal return at 36% of GDP falls in at least 96% of paired draws. The result weakens with changes in sample and forecast controls. The rate that maximizes revenue is particularly sensitive to the upper end of the grid. The 90–95% probability of a lower peak applies to the five core specifications on the original grid.

![Two measures of the horizon effect](../results/targeted/figures/horizons.png)

[Vector figure](../results/targeted/figures/horizons.pdf) · [Paired results](../results/targeted/robustness/horizons.csv) · [Original summaries](../results/targeted/robustness/published.csv) · [Refit checks](../results/targeted/robustness/refit_differences_pp.csv)

## Year 30 versus year 1 without reinvestment

Each comparison uses the same parameters at both horizons. The first column of estimates gives the median paired change in the rate maximizing discounted gross receipts, in percentage points. “Lower” counts strict declines. “Tied edge” counts draws that maximize at the same grid endpoint in both periods. “At cap” refers to year 30. The last three columns report the median marginal fiscal return at each horizon and the frequency of a paired decline. This return is the slope of discounted receipts around a 36% tax burden divided by discounted trend output. One means full mechanical pass-through and zero means no marginal gain.

| Specification | Shift | Lower | Tied edge | At cap | Year 1 | Year 30 | Return falls |
|---|---:|---:|---:|---:|---:|---:|---:|
| Primary | −33.0 | 93.9% | 3.0% | 5.1% | 0.601 | 0.055 | 98.0% |
| Adler | −27.0 | 94.3% | 0.6% | 5.0% | 0.496 | −0.050 | 98.2% |
| Markov | −32.5 | 90.2% | 9.0% | 9.4% | 0.715 | 0.174 | 96.3% |
| Baseline AFG | −31.5 | 94.0% | 1.9% | 5.0% | 0.575 | 0.032 | 98.0% |
| Unanticipated | −32.0 | 92.8% | 3.2% | 6.3% | 0.610 | 0.075 | 97.3% |
| Extended IMF | −26.0 | 85.8% | 2.2% | 12.9% | 0.495 | −0.040 | 89.8% |
| US | −28.5 | 73.5% | 19.9% | 24.3% | 0.767 | 0.181 | 88.9% |
| A · Full sample | −32.0 | 92.8% | 3.3% | 6.7% | 0.594 | 0.062 | 96.9% |
| B · Matched | −20.5 | 67.0% | 22.7% | 31.6% | 0.690 | 0.380 | 82.8% |
| C · Pre-announcement | −18.5 | 62.2% | 31.8% | 37.2% | 0.761 | 0.425 | 86.1% |
| C · Pre-implementation | 0.0 | 43.0% | 55.9% | 56.9% | 0.933 | 0.631 | 79.6% |
| D · Fiscal stress | 0.0 | 25.3% | 72.0% | 74.2% | 0.924 | 0.845 | 58.8% |
| C · Unanticipated | 0.0 | 35.9% | 59.6% | 63.5% | 0.891 | 0.702 | 67.8% |

The primary median falls from 75% to 38%. The median of the differences is −33 points. These summaries describe different features of the joint distribution. Likewise, a decline in the marginal return can leave it positive at year 30.

**Censoring.** The half-point grid starts at 5%. The table uses an 80% upper limit. In the fiscal-stress fit, the probability of a strictly lower peak is 25.3%. If every pair tied at a common endpoint were ordered leftward beyond the grid, that frequency would reach 97.3%. The horizontal lines in the figure depict these two treatments of tied endpoints. The endpoints describe sensitivity to the treatment of ties. They do not measure sampling uncertainty. Only 3.6% of pairs in that fit have both peaks strictly inside the grid. Deleting censored draws would select a different population. Repeating the optimization with 70% and 95% ceilings gives 21.2% and 29.8% strict declines for fiscal stress and 92.8% and 94.5% for the primary fit. The wider grid probes the numerical boundary and carries substantial extrapolation risk.

**Scope.** The 23 original summaries give 89.8–94.8% strict declines across the five core specifications, 86.3% for the extended IMF sample, 71.4% for the US and 55.2–98.8% across all variants. In all 22 with reported marginal returns, the median declines. The original Adler summary omits these returns. The paired calculations above use 2,000 primary draws (seed 142) and the 1,200 archived certification draws per other core and alternative model. These compact archives use different draw selections from the paper's summaries, so individual frequencies can differ slightly. The last six rows use 1,200 joint draws per new forecast fit. All 24 peak estimates at years 1, 5, 10 and 30, and all six year-30 ceiling shares, agree with the paper within 0.05 percentage point. There were no divergent transitions. The largest reported R-hat was 1.0072.

## Reinvestment and fiscal capacity

Three comparisons use a 30-year horizon. They answer different questions.

1. **Maximum gross revenue.** Allocate half of positive extra receipts to investment and hold the output elasticity of public capital at 0.156, the median of the paper's 900-draw calibration. Allow immediate installation. On the 80% grid, the primary median paired gain in maximum receipts is **1.84% of the original maximum** with a median peak shift of **zero**. Net of costs at the new gross optimum the median change is −0.55% of the original maximum. Across the five core fits gross gains range from 1.52% to 3.95%. The exercise optimizes gross revenue only. See [both grids](../results/targeted/robustness/optima.csv).
2. **A common 37% tax burden.** Compare each allocation to the same tax increase without reinvestment. With full immediate spending and the same fixed elasticity, between 29% and 40% of core draws generate enough additional tax receipts to more than cover spending. Positive gross gains are built into the productive technology whenever it adds usable capital and the output cap does not bind. [Fixed-technology scenarios](../results/targeted/robustness/investment.csv) include smaller shares, a delay and different elasticities. The [main spending exercise](targeted_spending.md) instead allows productivity to vary by draw.
3. **Signed empirical responses.** Use the paper's estimated investment responses, allowing either sign. Commit the full mechanical one-point tax increment each year, irrespective of realized shortfalls. Gross gains occur in 96.7% of primary draws, while net gains occur in 8.0%. Across the six forecast fits the corresponding ranges are 96–97% and 8–10% after rounding. The alternative compact archives only retain the tax block, so this check covers the primary model and the six refits. See [paired ex ante comparisons](../results/targeted/robustness/ex_ante.csv). Of 22 original summaries with both policies, 21 show a higher median year-30 marginal return under full ex ante investment. The exception is the observational-only memory model.

These scenarios leave household utility, the value of public services and the opportunity cost of alternative uses of revenue outside the calculation. They support a conditional claim about capacity, with no general implication that a tax-financed project pays for itself.

## Reproduction

Follow the [additional analysis instructions](targeted.md#reproduction). The comparison uses the paper's four-factor tax kernel, quadratic distortion, baseline growth of 1.5%, discount factor of 0.96 and a cap of ±3.5 on log output deviations. The local slope uses 35.5% and 36.5%. The CSVs give fractions for probabilities, percentage points for rate changes and percentages of initial GDP for present values at a fixed tax rate. Draws are paired within a model. Models share underlying data and should not be counted as independent replications.
