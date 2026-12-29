# Beyond the Laffer Curve: What Tax Reforms Reveal about Fiscal Capacity and Welfare

## Abstract

The Laffer curve describes how government revenue initially rises with tax rates but can eventually decline as higher taxation erodes the tax base. The extent to which this upper limit on fiscal capacity depends on the time horizon and the use of tax proceeds remains poorly understood. We develop a dynamic framework linking historical tax reforms to permanent changes in taxation and show that the timing of economic adjustment alone can reverse the fiscal return to a tax increase. In sixteen OECD economies, the estimated annual revenue gain is smaller on average in years two to ten than in the first two years, even when cumulative gains rise. At a tax share of 36% of GDP, each of five core models assigns a probability above 96% to a lower marginal fiscal return over thirty years than over one year. Productive public investment, however, can raise the revenue ceiling by expanding the future tax base, even when the revenue-maximizing tax share changes little. Our findings call for a shift in emphasis from identifying the revenue-maximizing tax burden to designing tax and expenditure policies that jointly sustain economic activity, finance public services and improve social welfare over time.

![Figure 1 from the paper](docs/figure-1.png)

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Table guide](docs/tables.csv) · [Replication notes](docs/replication.md) · [Additional analyses](docs/targeted.md)

## Repository

- [Data](data/processed/) contains the three harmonized panels and the data audit. [Sources](docs/sources.csv) records the versions used.
- [Analysis](src/laffer_curve/) and [scripts](scripts/) build the panels, fit the models and draw the figures.
- [Results](results/) contains estimates, diagnostics and posterior draws. [Paper](paper/) contains the manuscript and all 17 figures.

## Reproduce

Use Python 3.13 in a fresh environment. From the repository root, run

~~~sh
python -m pip install -r requirements-tested.txt
python replicate.py tests
python replicate.py figures --work output
~~~

To rerun the analysis from the frozen raw inputs, use the full replication archive and run `python replicate.py full --work refit`. See the [replication notes](docs/replication.md) for the data versions, runtime and paper build.
