# Render the paper figures

Use Python 3.11 or later and install the analysis package from the repository root.
The renderer uses NumPy, SciPy, pandas, Matplotlib and the project's Phase IV analysis code.
With the analysis results and processed panel in place, run

```sh
python -m pip install -e .
python scripts/render_figures.py build/paper
```

To read the results and processed data from a different checkout, use
`python scripts/render_figures.py build/paper --repo /path/to/laffer-curve`.
The default input directory is the repository containing this script.
Run with Python's normal checks enabled, without `-O`.

The renderer reads eleven JSON files under `results/`, five CSVs under `results/targeted/` and
`data/processed/causal_panel_16.csv`. For Figure 4, it re-estimates the
22 responses used in the linear programs and checks them against the
published four-decimal response vector. It then solves the programs at
full precision. The other figures use the saved analysis results.

The script writes the following files beneath the output directory, replacing
files of the same name after all seventeen plots pass their checks.

- `figures/fig1.pdf` through `figures/fig8.pdf` and `figures/figS1.pdf` through `figures/figS9.pdf` are the vector figures for LaTeX.
- `Sources.csv` records the relative path and Git blob ID of each input. The commit is blank because local files can differ from a commit.
- `plot_data.json` contains the compact series for Figure 8 and selected supplementary figures. Figure 2 also reads the historical paths and estimates directly. Figures 6, S5 and S9 read the spending, validation and horizon comparison CSVs.

The paper PDFs use Arial. Matplotlib falls back to Liberation Sans and then
DejaVu Sans. Font choice and Matplotlib version can affect PDF layout and bytes.

