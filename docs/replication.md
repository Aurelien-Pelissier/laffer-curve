# Replicating the paper

Version 1.1.1 follows the [Overleaf source at 44e8e2d](https://github.com/Aurelien-Pelissier/laffer-curve-latex/tree/44e8e2da20394e5b0fcae02af0cd825983a96a34). The [table index](tables.csv) gives each table’s page, source line and result files. Paths in the last column are relative to [results](../results/) unless specified. Bare names denote JSON files.

## Environment

Extract the archive to a short path. Run the commands below from the directory containing `replicate.py`. Use a fresh virtual environment with Python 3.13. The reference run used Python 3.13.12 on Windows with CPU JAX. After installation, verification and figure generation run offline.

Install Liberation Sans Regular and Bold. The renderer searches standard font folders including /usr/share/fonts/truetype/liberation2. If needed, point the environment variable LIBERATION_FONT_DIR at the directory containing LiberationSans-Regular.ttf and LiberationSans-Bold.ttf. For instance, in PowerShell use $env:LIBERATION_FONT_DIR = "C:\fonts". The reference Matplotlib plots use Arial. Font versions and substitutions can affect text spacing.

~~~sh
python -m pip install -r requirements-tested.txt
python replicate.py verify
python replicate.py tests
python replicate.py figures --work output
python scripts/check_investment_iterations.py
~~~

Verification checks every listed file against SHA256SUMS. Tests requiring omitted files may skip. The figure command writes 18 PDFs under `output/figures`, an input list, selected plot data and checks of the bounds and mixture calculations. Figure 4 uses the 22 saved responses at full precision when the panel is absent. The investment check compares iteration limits of 7, 24 and 80 on the same draws.

## Obtain inputs for re-estimation

Read [RIGHTS.md](../RIGHTS.md) and the [file register](rights.csv) first. Use only sources you are authorized to access. If you have already downloaded the IMF ZIP, place it in a folder named `local-inputs` alongside `replicate.py` before running the command. The helper uses matching local files first, then downloads missing external inputs from the listed providers and writes only files matching the frozen SHA-256 values. Run it from an extracted copy. Do not redistribute this restored directory.

~~~sh
python restore_inputs.py --download --from-dir local-inputs
~~~

If a request fails, save an authorized copy under the filename in the path or provider_file column, or preserve the directory layout relative to data/raw. Use a folder such as `local-inputs` and retry locally. Unrelated files and differing versions are left untouched. The helper can also use a prior authorized data/raw directory. It accepts ZIP archives from providers and compares individual members. Text line endings may be restored to match the frozen copy.

- For [IMF WP/24/210](https://www.imf.org/en/publications/wp/issues/2024/09/27/an-updated-action-based-dataset-of-fiscal-consolidation-554986), obtain the [appendix data](https://www.imf.org/-/media/files/publications/wp/2024/datasets/wp24210.zip) as `wp24210.zip` or save the 28,248-byte workbook as `adler2024_wp24210.xlsx`. Automated access returned HTTP 403 during validation. If the publisher link is unavailable, request the original appendix from the IMF or the paper authors. The manually downloaded ZIP was verified against the frozen workbook. Leave the ZIP intact in `local-inputs`. The helper extracts `Table_A1_A2_An Updated Action-based Dataset of Fiscal Consolidation.xlsx` by matching the workbook SHA-256 digest `bdb9670e7c199f49ecf8ab77d6ea0f5366858f41209175050ea96134e55b619b`. No conversion to CSV is needed.
- For the [Harvard Dataverse deposit](https://doi.org/10.7910/DVN/J104NQ), save the [Figure 1 archive](https://dataverse.harvard.edu/api/access/datafile/12053905) as `afg2019_replication_package.zip`. Only NewComponents1978-2014_final.xlsx is required.
- For the [IMF Global Fiscal Actions data](https://data.imf.org/en/datasets/IMF%3AWP_GFA/IMF%3AGFA), use GFApubcsv.zip. For all other inputs use the exact source links in the register. Live files can change. An updated file requires a separately documented analysis.

~~~sh
python restore_inputs.py --from-dir local-inputs
python restore_inputs.py
~~~

With no arguments the helper checks all 38 required inputs without using the network.

## Rebuild

Use a new output directory for each command. The packaged estimates are preserved.

~~~sh
python replicate.py panels --work quick
python replicate.py full --work refit
~~~

- `panels` rebuilds the panels and data audit, then estimates the attenuation exercise in Table S5.
- `full` starts from the inputs with an empty results directory. It builds the panels, runs the 14 original stages and eight additional scripts including six forecast model refits, runs the tests, compares results and redraws the figures. Allow several hours on a multicore CPU. The default is three workers. Set `LAFFER_WORKERS` to reduce parallelism if needed.
- The new results are under `refit/laffer-curve/results`. Inspect `refit/comparison.csv` even if the process completed successfully. Run `python replicate.py compare --work refit` to repeat this comparison. It checks panel and audit files byte for byte and compares JSON values and numeric CSV cells with absolute tolerance 1e-8 or relative tolerance 1e-7. CSV headers and text are compared exactly. Draw arrays are preserved separately. Differences in libraries and hardware may affect sampling, diagnostics and output bytes.

## Manuscript

Run `python replicate.py paper --work typeset` to draw all figures and compile `typeset/main.pdf` with pdfLaTeX and BibTeX. The paper directory also compiles directly with its included figures. Tables and prose are typeset in LaTeX. Compiling preserves their reported values. Check a new fit against the table index before substituting new results.

## Checks and interpretation

[Regenerated files](regenerated.csv) records hashes for the three panels and four omitted row-level tables. For the four [omitted JSON arrays](omitted-rows.json) the comparison checks counts only. A local full run retains the generated rows.

Figures 2, S5 and S10 use the historical estimates and validation predictions. Figure 2 averages the responses within each indicated period. Table S5 panel D reports Webb bootstrap inference, while Figure S10 panel C uses CR2 intervals. Figure S9 uses paired draw frequencies from results/targeted/robustness/horizons.csv. Table S23 distinguishes the expanded welfare sample from the common sample.
