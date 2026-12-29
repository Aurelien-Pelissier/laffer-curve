# Additional analyses of fiscal capacity

The [paper](../paper/main.pdf) uses all five analyses. Version 1.1.0 retains the frozen inputs from 1.0.0. The [table guide](tables.csv) locates the estimates and the links below give the sensitivity checks.

| Question | Main finding | Evidence |
|---|---|---|
| How much of a tax increase can public investment recover? | With immediate installation, investing all positive additional receipts raises median gross receipts but reduces resources after costs. Only 23% of investing draws cover the cost at year 30. | [Scenarios and break-even productivity](targeted_spending.md) |
| Can historical announcements identify an allocation effect? | Only two investment cuts have a close same-country comparison under the forecast and size checks. The sign changes with coverage. | [Composition and overlap](targeted_composition.md) |
| Do the short-run models forecast years 6–10? | The four-factor memory fit understates losses at all ten evaluation points. A flat forecast has smaller errors in both panels. The joint test has limited power. | [Validation and year-30 sensitivity](targeted_validation.md) |
| Does the horizon result survive changes of model? | The decline in the marginal return at 36% is more consistent across specifications than the ordering of the two peak rates. Many peak estimates reach the grid ceiling. | [Paired draws and grid limits](targeted_robustness.md) |
| Do annual receipts fall on a fixed sample? | The estimated annual response falls by 2.09 log points with strict forecast timing. Evidence is sensitive to small-sample inference. Cumulative receipts can still rise. | [Historical comparisons](targeted_historical.md) |

## Manuscript figures and standalone comparisons

| Manuscript | Standalone preview | Standalone PDF |
|---|---|---|
| [Figure 6](../paper/figures/fig6.pdf) | [Investing the proceeds](../results/targeted/figures/spending.png) | [PDF](../results/targeted/figures/spending.pdf) |
| [Figure 2C–D](../paper/figures/fig2.pdf) and Table S5 | [Changing and fixed samples](../results/targeted/figures/historical.png) | [PDF](../results/targeted/figures/historical.pdf) |
| [Figure S9](../paper/figures/figS9.pdf) and Table S12 | [Horizon comparisons](../results/targeted/figures/horizons.png) | [PDF](../results/targeted/figures/horizons.pdf) |
| [Figure S5](../paper/figures/figS5.pdf) and Table S17 | [Held-out output losses](../results/targeted/figures/holdout.png) | [PDF](../results/targeted/figures/holdout.pdf) |

Use the expenditure calculation as a conditional illustration. Gross revenue, money left after spending and welfare are distinct outcomes. The small number of comparable announcements limits what historical data can say about the policy experiment.

## Reproduction

Use the [tested Python 3.13 environment](replication.md). From the root of this checkout, run the following commands to rebuild the fiscal simulations and draw comparisons. The figures use these outputs and the supplied historical and validation results.

~~~sh
python -m pip install -r requirements-tested.txt
python scripts/targeted_spending.py
python scripts/targeted_all_draws.py
python scripts/targeted_robustness.py
python scripts/targeted_productivity.py
python scripts/targeted_figures.py
python -m pytest -q
~~~

To rebuild the historical estimates and the six forecast posteriors, place the replication archive's frozen `data/raw/` inputs in the same location under this checkout. Check [the inventory](inputs.csv) before running. The last command below runs six Bayesian fits on CPU and is optional when using the included [forecast draws](../results/targeted/forecast_draws/). Set `LAFFER_WORKERS=1` for sequential estimation on a smaller machine. The default is three workers for the targeted refit.

~~~sh
python scripts/targeted_historical.py
python scripts/targeted_composition.py
python scripts/targeted_validation.py
python scripts/targeted_refit.py
~~~

After a refit, rerun the robustness, productivity, figure and test commands. All new outputs live under [results/targeted](../results/targeted/). The full replication command runs all nine scripts in dependency order. It exports paired draws in a separate refit after the original foresight stage. Run `python replicate.py figures --work output` to draw the manuscript figures from the resulting files. Counts in the reports use different units, including draws, country-years, announcements, implementation spells and evaluation horizons. They should not be pooled as independent observations.
