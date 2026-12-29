# Replicating the paper

Version 1.1.0 uses the same refreshed inputs as 1.0.0. The [additional analyses](targeted.md) now underpin Figures 2, 6, S5 and S9, Tables S5, S12 and S17, and the discussion of investment cuts in the appendix. The [table index](tables.csv) gives each table’s page, source line and result files. Paths in the last column are relative to [results](../results/) unless specified. Bare names denote JSON files.

## Environment

Extract the archive to a short path. Run the commands below from the directory containing `replicate.py`. Use a fresh virtual environment with Python 3.13. The reference run used Python 3.13.12 on Windows with CPU JAX. After installation the analysis runs offline.

~~~sh
python -m pip install -r requirements-tested.txt
python replicate.py tests
python replicate.py figures --work output
python scripts/check_investment_iterations.py
~~~

The GitHub checkout includes the three panels, estimates and draws. One workbook test skips when the raw IMF file is absent. The figure command writes 17 PDFs under `output/figures`, a list of inputs, selected plot data and checks of the bounds and mixture calculations. See [figure details](../scripts/FIGURES.md) for fonts and data dependencies. The investment check compares iteration limits of 7, 24 and 80 on the same draws. The median peak is unchanged between the two longer runs, although the marginal revenue score still moves.

## Full replication archive

Use the full archive for the following commands. Use a new output directory each time. The estimates supplied with the paper are preserved.

~~~sh
python replicate.py verify
python replicate.py panels --work quick
python replicate.py full --work refit
~~~

- `verify` checks the archive inventory and the 43 files in [inputs.csv](inputs.csv).
- `panels` rebuilds the panels and data audit, then estimates the attenuation exercise in Table S5.
- `full` starts from the inputs with an empty results directory. It builds the panels, runs the 14 original stages and nine additional scripts including six forecast model refits, runs the tests, compares results and redraws the figures. Allow several hours on a multicore CPU. The default is three workers. Set `LAFFER_WORKERS` to reduce parallelism if needed.
- The new results are under `refit/laffer-curve/results`. Inspect `refit/comparison.csv` even if the process completed successfully. Run `python replicate.py compare --work refit` to repeat this comparison. It checks panel and audit files byte for byte and compares JSON values and numeric CSV cells with absolute tolerance 1e-8 or relative tolerance 1e-7. CSV headers and text are compared exactly. Draw arrays are preserved separately. Differences in libraries and hardware may affect sampling, diagnostics and output bytes.

## Manuscript

Run `python replicate.py paper --work typeset` to draw all figures and compile `typeset/main.pdf` with pdfLaTeX and BibTeX. The paper directory also compiles directly with its included figures. Tables and prose are typeset in LaTeX. Compiling preserves their reported values. Check a new fit against the table index before substituting new results. In the full archive, `python support/check_tables.py` reconstructs the previous source and applies the revision patch. This verifies the manuscript text. The check does not independently estimate each reported value.

## Data versions and interpretation

[Sources](sources.csv) records the release and original hashes for 39 source entries. The original manifests in `data/raw` describe the earlier downloads. For the present analysis, 24 files match those manifests. The 14 replacements cover eight OECD, one Tax Foundation and five World Bank files. Two World Bank extracts reconstruct the indicators used in the analysis, covering 15 of 17 original WDI series and one of five WGI series. Five extracted AFG files supply the last entry. The original ZIP was unavailable for verification. Use the frozen inputs for replication. Live downloads can change coverage and values.

The full archive includes earlier estimates, checks of sample coverage, longer diagnostic chains and optional download tools under `support/`. The earlier estimates serve as a comparison. The 30-year primary median moved from 37.5% to 38.0% of GDP. The five core medians span 35% to 44%. All 64 classifications in Table 1 were unchanged. Table S5 uses the updated projections. Table S23 distinguishes the expanded welfare sample from the common sample. Four initial diagnostic fits exceeded a maximum R-hat of 1.01. Their longer runs were all below 1.003.
