# Beyond the Laffer Curve: What Tax Reforms Reveal about Fiscal Capacity and Welfare

## Abstract

The Laffer curve relates tax rates to revenue. At its peak, erosion of the tax base offsets the mechanical gain from a higher rate. For governments financing long-term commitments, the timing of that erosion and the use of the proceeds both matter. We develop a dynamic framework linking the revenue effects of historical reforms to those of permanent changes in taxation. Narrative evidence from sixteen OECD economies shows that receipts rise in the first years after a tax increase. Over a decade, lower output absorbs most of the initial gain in the baseline estimates. Across five structural models, median estimates of the tax share that maximizes discounted revenue over thirty years range from 35% to 44% of GDP. Productive public investment can expand the future tax base even when the revenue-maximizing share changes little. These findings support evaluating tax instruments jointly with the expenditures they finance, with the aim of sustaining public services and improving social welfare over time.

![Figure 1 from the paper](docs/figure-1.png)

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Table guide](docs/tables.csv) · [Replication notes](docs/replication.md) · [Additional analyses](docs/targeted.md)

## Repository

- [Data](data/processed/) contains the three harmonized panels and the data audit. [Sources](docs/sources.csv) records the versions used.
- [Analysis](src/laffer_curve/) and [scripts](scripts/) build the panels, fit the models and draw the figures.
- [Results](results/) contains estimates, diagnostics and posterior draws. [Paper](paper/) contains the manuscript and all 15 figures.

## Reproduce

Use Python 3.13 in a fresh environment. From the repository root, run

~~~sh
python -m pip install -r requirements-tested.txt
python replicate.py tests
python replicate.py figures --work output
~~~

To rerun the analysis from the frozen raw inputs, use the full replication archive and run `python replicate.py full --work refit`. See the [replication notes](docs/replication.md) for the data versions, runtime and paper build.
