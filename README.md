# Beyond the Laffer Curve: How Governments Shape Their Fiscal Capacity

[![Zenodo DOI for all versions](https://zenodo.org/badge/DOI/10.5281/zenodo.25772621.svg)](https://doi.org/10.5281/zenodo.25772621)

## Abstract

The Laffer curve describes how government revenue initially rises with tax rates but can eventually decline as higher taxation erodes the tax base. The extent to which this upper limit on fiscal capacity depends on the time horizon and the use of tax proceeds remains poorly understood. We develop a dynamic framework linking historical tax reforms to permanent changes in taxation and show that the timing of economic adjustment alone can reverse the fiscal return to a tax increase. In our baseline estimates for sixteen OECD economies, lower output absorbs most of the initial revenue gains within a decade. Our models consistently place the revenue-maximizing tax share lower over thirty years than over one year. Productive public investment, however, can raise the revenue ceiling by expanding the future tax base, even when the revenue-maximizing tax share changes little. Our findings call for a shift in emphasis from identifying the revenue-maximizing tax burden to designing tax and expenditure policies that jointly sustain economic activity, finance public services and improve social welfare over time.

![Figure 1 from the paper](docs/figure-1.png)

[Read the paper](paper/main.pdf) · [LaTeX source](paper/main.tex) · [Table guide](docs/tables.csv) · [Replication notes](docs/replication.md)

## Repository

- [Data](data/raw/) includes 27 inputs. See [rights and credits](RIGHTS.md) and the [file register](docs/rights.csv) for the sources and terms.
- [Analysis](src/laffer_curve/) and [scripts](scripts/) build the panels, fit the models and draw the figures.
- [Results](results/) contains estimates, diagnostics and posterior draws. [Paper](paper/) contains the manuscript and all 18 figures.

## Reproduce

Use Python 3.13 in a fresh environment and install [Liberation Sans](docs/replication.md#environment) for the figures. From the repository root, run

~~~sh
python -m pip install -r requirements-tested.txt
python replicate.py verify
python replicate.py tests
python replicate.py figures --work output
~~~

These commands verify the package and redraw all 18 figures from saved estimates. A full refit requires 11 external files. See the [replication notes](docs/replication.md) for downloads, the manual IMF option and how to rebuild the three panels.
