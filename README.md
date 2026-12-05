# Beyond the Static Laffer Curve

Companion code, data-fetching pipeline, and reproducible empirical results for:

> **Beyond the Static Laffer Curve: Causal Reconstruction of Growth-Adjusted Optimal Taxation**  
> Aurélien Pélissier (`aurelien.pelissier.38@gmail.com`)

Companion LaTeX manuscript repository: [`Aurelien-Pelissier/laffer-curve-latex`](https://github.com/Aurelien-Pelissier/laffer-curve-latex)

## Overview

Rather than treating the revenue-maximizing tax burden as a single static constant, this repository reconstructs a family of dynamic, growth-adjusted Laffer curves indexed by **optimization horizon** ($T \in \{1, \dots, 50\}$ years), **tax composition**, **productive government spending share** ($\phi_G$), and **country-specific structural dynamics** across 16 core OECD economies (within a harmonized 38-country OECD panel spanning 1965–2023).

Key components:
- **`scripts/fetch_data.py`** — Downloads all public datasets directly from official APIs/DOIs with cryptographic SHA-256 checksums written to `data/raw/manifest.json`:
  - Penn World Table 11.0 (`doi:10.34894/FABVLR`, 1950–2023)
  - OECD Revenue Statistics (`DF_RSOECD`, 1965–2024), statutory CIT (`DF_CIT`), average PIT+SSC (`DF_PIT_AV_COMB`)
  - OECD Main Science and Technology Indicators (`DF_MSTI`, 1981–2024)
  - OECD COFOG General Government Expenditure by Function (`DF_TABLE11`, 1970–2024)
  - IMF DataMapper API (WEO & Public Finances in Modern History, 1950–2025)
  - World Bank WDI API (innovation, WIPO patent applications, demographics, macro controls)
  - Alesina, Favero & Giavazzi (2019) narrative fiscal plans (`doi:10.7910/DVN/J104NQ`, 16 OECD countries, 1978–2014)
  - Extended IMF action-based consolidation panel (1978–2020, Heimberger & Matzner 2026)
  - U.S. Romer & Romer (2010) / Ramey (2016) quarterly narrative tax shocks (1945–2015)
- **`scripts/build_panel.py` & `src/laffer_curve/data.py`** — Harmonizes raw downloads into balanced panels (`data/processed/`) and writes a missingness/outlier QC report (`data/processed/data_audit.json`).
- **`src/laffer_curve/theory.py`** — Exact numerical solvers and verifiers for Propositions 1–3 (first-order dynamic Laffer condition under discrete Volterra/exponential memory kernels, horizon-shift monotonicity, closed-form peaks, and the memory-reversal witness).
- **`src/laffer_curve/local_projections.py`** — Jordà (2005) two-way fixed-effects panel Local Projections with Driscoll–Kraay and country-clustered SEs, uncontrolled pre-trend checks, granular instrument & spending decompositions, state-dependent tax-level interaction tests, DerSimonian–Laird cross-country heterogeneity meta-analysis, and U.S. sign-asymmetry tests.
- **`src/laffer_curve/bayesian_model.py`** — Two-stage modular cut-Bayes hierarchical memory-dependent dynamical model in JAX + NumPyro (4-chain NUTS, $\hat{R} \le 1.005$, 0 divergences across all 17 fitted models).
- **`src/laffer_curve/simulation.py`** — Posterior dynamic Laffer surface reconstruction, spending-policy recycling sweep, 16-country atlas, endogenous debt-to-GDP trajectories with empirically estimated real interest-rate spread, path-dependent memory-overhang counterfactuals, and multi-instrument efficiency analysis.
- **`scripts/run_all.py`** — Parallelized master pipeline reproducing every JSON and NPZ artifact in `results/`.

## Quick Start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# 1. Fetch raw public datasets (writes data/raw/manifest.json with SHA-256 hashes)
.venv/bin/python scripts/fetch_data.py

# 2. Harmonize panels and run missingness/outlier audit
.venv/bin/python scripts/build_panel.py

# 3. Run unit and data-integrity tests
.venv/bin/pytest -q

# 4. Run full local projections, 17 4-chain NUTS models, Laffer surfaces & OOS validation
XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u scripts/run_all.py
```

## Summary of Main Empirical Results

| Specification | $\tau^*_1$ | $\tau^*_5$ | $\tau^*_{10}$ | $\tau^*_{30}$ [90% CI] | $\mathbb{P}(\tau^*_{30} < \tau^*_1)$ |
|---|---:|---:|---:|---:|---:|
| Primary (`causal_memory_quad`, $\phi_G=0$) | 70.0% | 43.0% | 36.5% | 36.0% [25.0, 80.0] | 0.939 |
| Log-linear (`causal_memory_linear`) | 80.0% | 45.8% | 36.0% | 35.0% [22.5, 80.0] | 0.921 |
| Neoclassical wedge (`causal_memory_wedge`) | 57.5% | 41.5% | 36.5% | 36.0% [27.5, 55.0] | 0.961 |
| Markov, no memory (`causal_markov`) | 75.0% | 63.5% | 57.0% | 43.0% [28.5, 80.0] | 0.924 |
| Pre-trend-augmented LP (`causal_aug_ctrl`) | 79.0% | 53.5% | 46.5% | 47.5% [31.0, 80.0] | 0.799 |
| Extended IMF 1978–2019 (`causal_imf_ext`) | 80.0% | 53.5% | 45.0% | 45.0% [25.0, 80.0] | 0.778 |
| U.S. Romer–Romer 1951–2007 (`causal_us_rr`) | 80.0% | 80.0% | 64.2% | 76.0% [34.5, 80.0] | 0.507 |
| Observational only (`obs_only_memory`) | 80.0% | 80.0% | 80.0% | 63.5% [49.0, 80.0] | 0.885 |

Recycling marginal tax revenue into productive government spending shifts the primary 30-year median peak from **36.0%** ($\phi_G = 0$) to **37.0%** (historical narrow public investment share, 7.4%), **42.0%** (broad productive spending share, 36.8%), and **58.0%** ($\phi_G = 1.0$). Wide 90% credible intervals—particularly in the upper tail and at the single-country level—underscore that long-horizon extrapolation uncertainty is a first-order feature of the empirical evidence.

## Repository Layout

```text
laffer-curve/
├── data/
│   ├── raw/manifest.json         # Cryptographic provenance (SHA-256, URLs, timestamps)
│   └── processed/                # Harmonized OECD-38, core-16, U.S. Ramey panels + audit
├── results/                      # Complete LP, MCMC, Laffer surface, OOS & experiment log
├── scripts/
│   ├── fetch_data.py             # Live public API / DOI downloader
│   ├── build_panel.py            # Panel builder & QC audit
│   └── run_all.py                # Parallel NUTS & simulation runner
├── src/laffer_curve/             # Modular Python package
└── tests/                        # Unit & data-integrity tests (pytest)
```

## License

MIT License (code). Third-party public datasets remain subject to the terms of their respective institutional providers.
