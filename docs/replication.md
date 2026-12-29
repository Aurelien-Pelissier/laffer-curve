# Replication guide

Use a fresh checkout for each run. The scripts write to the same paths as the saved results. Install the dependencies and run the checks in the [README](../README.md). One test skips if the Adler workbook is missing.

## Re-estimate the revenue responses

The [processed panels](../data/processed/) are included. Run **python scripts/fetch_phase1.py** from the repository root. It retrieves the [Penn World Table](https://dataverse.nl/api/access/datafile/554030), [EU fiscal series](https://raw.githubusercontent.com/heimbergecon/fiscalmacroEU/main/Replication%20V3/data/data_select.dta), four IMF DataMapper series and the two IMF archives below. It checks the five files against [manifest.json](../data/raw/manifest.json) before saving them.

If IMF blocks scripted downloads, save both ZIPs in a folder and run **python scripts/fetch_phase1.py --inbox PATH_TO_FOLDER**. The script also accepts the extracted files under the names in the last column.

| Download | File in archive | Save as |
|---|---|---|
| [IMF WP/24/210](https://www.imf.org/-/media/files/publications/wp/2024/datasets/wp24210.zip) | Table_A1_A2_An Updated Action-based Dataset of Fiscal Consolidation.xlsx | adler2024_wp24210.xlsx |
| [IMF Global Fiscal Actions](https://data.imf.org/-/media/GFA/GFApubcsv.zip) | GFA_pub.csv | imf_gfa_2026.csv |

Once all five checks pass, run the following from the repository root.

~~~sh
python -m pytest -q
python scripts/run_jpube_phase1.py
~~~

Inspect [jpube_phase1_attenuation.json](../results/jpube_phase1_attenuation.json) under **analysis_1a_attenuation**. Each specification reports estimates by horizon under **D_T**.

## Rebuild the panels and run all stages

The three [manifests](../data/raw/) record the paper's raw files and checksums. For an exact replication use the original inputs. Live downloads can change both the samples and the estimates. The fetch scripts overwrite manifests, so keep a separate copy of the originals for comparison. For a new data vintage, start with the two IMF files above and the [IMF codebook](https://data.imf.org/-/media/GFA/gfa_codebook.xlsx), then run

~~~sh
python scripts/fetch_data.py
python scripts/fetch_welfare_data.py
python scripts/fetch_jpube_data.py
~~~

Check for missing files, including the World Bank extracts **wdi_welfare_governance.csv** and **wgi_governance.csv**, which the welfare script expects locally. Once all inputs are available, run the following in order. The structural fits use JAX and NumPyro and can take many hours. For CPU runs, set XLA_FLAGS to `--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false` and set OMP_NUM_THREADS and OPENBLAS_NUM_THREADS to 1.

~~~sh
python scripts/build_panel.py
python scripts/run_all.py
python scripts/run_foundational_audits.py
python scripts/run_imf_global_validation.py
python scripts/run_final_consolidation.py
python scripts/run_prosperity_welfare.py
python scripts/run_jpube_phase1.py
python scripts/run_jpube_phase3.py
python scripts/run_jpube_phase4.py
python scripts/run_jpube_phase5.py
python scripts/run_jpube_final_global.py
python scripts/run_jpube_final_foresight.py
python scripts/run_jpube_final_partial_id.py
python scripts/run_jpube_final_welfare_and_checks.py
python scripts/run_jpube_submission_audit.py
python -m pytest -q
~~~

These are the analysis stages. A clean run of the entire sequence against the original inputs remains unverified.
