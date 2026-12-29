# Beyond the Laffer Curve: What Tax Reforms Reveal about Fiscal Capacity and Welfare

## Abstract

The Laffer curve has long shaped debates over the limits of taxation by asking how far governments can raise taxes before revenue begins to fall. Yet the capacity to finance lasting public commitments depends on how economic activity adjusts over time and how governments use the resources they collect. We develop a dynamic framework for fiscal capacity that connects historical tax reforms to the long-run consequences of permanent taxation. Drawing on narrative evidence from 16 OECD economies, we find clear near-term revenue gains that become increasingly uncertain over a decade. Across five core structural models, median estimates of the revenue-maximizing tax burden over thirty years range from 35% to 44% of GDP. Crucially, governments can shape their own fiscal capacity through productive public investments that expand the future tax base. These findings call for a shift in fiscal policy from seeking the optimal level of taxation to jointly designing tax and expenditure policies that sustain economic growth and maximize social welfare.

![Discounted receipts and the sign of marginal revenue under fast and slow adjustment](docs/figure-1.png)

**Figure 1. Adjustment timing and the sign of marginal revenue.** Two economies have the same initial and long-run output losses. At a tax share of 38% of GDP, a tax increase raises ten-year discounted revenue in the slower-adjusting economy and lowers it in the faster-adjusting one.

[Aurélien Pélissier · Manuscript and figures](https://github.com/Aurelien-Pelissier/laffer-curve-latex)

## Repository guide

- [Data](data/) contains the [analysis panels](data/processed/) and [source manifests](data/raw/).
- [Scripts](scripts/) run the analyses implemented in [src/laffer_curve](src/laffer_curve/).
- [Results](results/) contains the estimates used in the paper. [Tests](tests/) check the data and results.

## Reproduce the results

From the repository root, with a Python 3.13 virtual environment active, check the saved results with

~~~sh
python -m pip install -r requirements.txt
python -m pytest -q
~~~

To re-estimate the revenue responses from the saved panels, download the five required inputs and run the analysis.

~~~sh
python scripts/fetch_phase1.py
python scripts/run_jpube_phase1.py
~~~

See the [replication guide](docs/replication.md) for the output, data sources and full workflow.

Code is licensed under MIT. Third-party data retain their providers’ terms.
