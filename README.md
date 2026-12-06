# Beyond the Laffer Curve

Companion code, data-fetching pipeline, and reproducible empirical results for:

> **Beyond the Laffer Curve: Causal Identification of Long-Run Fiscal Capacity**  
> Aurélien Pélissier (`aurelien.pelissier.38@gmail.com`)

Companion LaTeX manuscript repository: [`Aurelien-Pelissier/laffer-curve-latex`](https://github.com/Aurelien-Pelissier/laffer-curve-latex)

## Overview

Rather than treating long-run taxation as a single static Laffer peak, this repository reconstructs **horizon-dependent, causally certified fiscal capacity** indexed by optimization horizon ($T \in \{1, \dots, 50\}$ years), legislated tax instruments ($\mathbf{u}$), decoupled public-budget rules, regime-dependent fiscal memory, and economic objectives (revenue, output, debt sustainability, and CRRA social welfare) across 16 core OECD economies (within a harmonized 38-country OECD panel spanning 1965–2023).

Key components:
- **`scripts/fetch_data.py`** — Downloads all public datasets directly from official APIs/DOIs with cryptographic SHA-256 checksums written to `data/raw/manifest.json`:
  - Penn World Table 11.0 (`doi:10.34894/FABVLR`, 1950–2023)
  - OECD Revenue Statistics (`DF_RSOECD`, 1965–2024)
  - OECD Statutory Tax Rates (2000–2025): combined CIT (`DF_CIT`), average combined PIT+SSC (`DF_PIT_AV_COMB`), marginal combined PIT+SSC (`DF_PIT_MR`), and top statutory PIT / PIT+SSC rates (`DF_PIT_TOP_EARN_THRESH`)
  - OECD Main Science and Technology Indicators (`DF_MSTI`, 1981–2024)
  - OECD COFOG General Government Expenditure by Function (`DF_TABLE11`, 1970–2024)
  - IMF DataMapper API (WEO & Public Finances in Modern History, 1950–2024)
  - World Bank WDI API v2 (innovation, WIPO patent applications, demographics, macro controls)
  - Alesina, Favero & Giavazzi (2019) narrative fiscal plans (`doi:10.7910/DVN/J104NQ`, 16 OECD countries, 1978–2014)
  - Extended IMF action-based consolidation panel (1978–2020, Heimberger & Matzner 2026)
  - U.S. Romer & Romer (2010) / Ramey (2016) quarterly narrative tax shocks (1945–2007)
- **`scripts/build_panel.py` & `src/laffer_curve/data.py`** — Harmonizes raw downloads into balanced panels (`data/processed/`), constructs local PIT progressivity wedges ($\tau^{\mathrm{marg}} - \tau^{\mathrm{avg}}$) and marginal-to-average ratios, and writes a missingness/outlier QC report (`data/processed/data_audit.json`).
- **`src/laffer_curve/theory.py`** — Analytical solvers and verifiers for the dynamic Laffer first-order condition, exact Milgrom–Shannon (1994) strict single-crossing monotonicity, pure memory-decay ($\rho$) reversal witness, and discrete-time balanced-growth public capital stock evolution.
- **`src/laffer_curve/local_projections.py`** — Pre-trend-controlled Jordà (2005) two-way fixed-effects panel Local Projections with direct 4-factor responses ($K, A, H, L$), Driscoll–Kraay and country-clustered SEs, empirically estimated Ledoit–Wolf (2004) shrunk joint `28×28` and `27×27` IRF covariances, six-dimension two-regime memory diagnostics, and 2001–2014 statutory rate-versus-base decompositions.
- **`src/laffer_curve/bayesian_model.py`** — Exact Plummer (2015) / Jacob et al. (2017) two-stage **nested cut-Bayes** hierarchical dynamical model with exponential fiscal memory in JAX + NumPyro (blocking Stage-2 feedback onto Stage-1 marginals to numerical precision; $\hat{R} \le 1.0098$, 0 divergences across all 31 fitted full-sample and rolling/transfer models).
- **`src/laffer_curve/fiscal_capacity.py`** — Decoupled endogenous budget feedback with concave public capital accumulation ($K^G_t$, $\delta_G = 0.05$, calibrated $\hat{\eta}_G = 0.156$), legislated-instrument portfolio optimization and realized-ratio equivalence-failure counterfactuals, Giacomini & Kitagawa (2021) identification-robust Bayesian certification (`certified_positive`, `insufficient_evidence`, `certified_negative`), and four-objective fiscal optimum comparisons (revenue, output, fixed-real vs. GDP-share debt, and CRRA social welfare plus a Pigouvian externality counterexample).
- **`src/laffer_curve/simulation.py`** — Posterior dynamic Laffer surface reconstruction with explicit right-censoring at $\tau = 80\%$, spending-policy comparisons, country trajectories, and debt paths.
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

# 3. Run unit and data-integrity tests (13 tests)
.venv/bin/pytest -q

# 4. Run local projections, 31 nested cut-Bayes models (17 full + 14 OOS), fiscal-capacity & OOS analyses
XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u scripts/run_all.py
```

## Summary of Main Empirical Results

| Specification ($\varphi = 0$) | $\tau^*_1$ | $\tau^*_5$ | $\tau^*_{10}$ | $\tau^*_{30}$ [90% CI] | Cens.\ at 80% | $\mathbb{P}(\tau^*_{30} < \tau^*_1)$ |
|---|---:|---:|---:|---:|---:|---:|
| Primary pre-trend-aug. (`causal_aug_primary`) | >80% | 49.5% | 40.5% | 37.5% [25.0, >80] | 7.3% | 0.925 |
| Log-linear (`causal_aug_linear`) | >80% | 55.5% | 42.0% | 37.5% [23.0, >80] | 8.3% | 0.916 |
| Neoclassical wedge (`causal_aug_wedge`) | 61.5% | 45.5% | 39.5% | 37.5% [27.0, 58.5] | 2.0% | 0.969 |
| Minimal-control AFG (`causal_base_afg`) | 75.0% | 46.0% | 38.0% | 37.5% [25.5, >80] | 6.5% | 0.931 |
| Unanticipated AFG (`causal_unantic`) | 78.5% | 47.0% | 38.5% | 36.0% [24.5, 73.6] | 4.1% | 0.958 |
| Extended IMF 1978–2019 (`causal_imf_ext`) | 53.0% | 35.5% | 31.0% | 33.5% [22.0, >80] | 10.6% | 0.862 |
| Shrunk memory (`causal_aug_shrunk`) | >80% | 63.0% | 53.0% | 44.0% [29.0, >80] | 10.6% | 0.894 |
| Markov, no memory (`causal_aug_markov`) | >80% | >80% | 73.5% | 49.0% [29.5, >80] | 13.6% | 0.864 |
| U.S. Romer–Romer 1951–2007 (`causal_us_rr`) | >80% | >80% | 65.8% | 76.0% [34.5, >80] | 48.3% | 0.506 |
| Observational only (`obs_only_memory`) | >80% | >80% | >80% | 63.5% [49.0, >80] | 11.5% | 0.885 |

Additional headline findings:
- **Envelope invariance of revenue-funded public investment:** Financing concave public capital ($K^G_t$) strictly from *realized* marginal tax revenue leaves $\tau^*_{30}$ nearly invariant (**37.5% → 38.5%** across $\varphi_{\mathrm{inv}} \in [0, 1]$), because $\partial R / \partial \tau = 0$ at the peak leaves zero marginal receipts to recycle.
- **Local causally certified fiscal space ($\alpha = 0.80$, core 5 OECD specs):** At observed 2023 tax-to-GDP ratios, **12/16** economies are certified positive at $T = 1$ year; by $T = 10$ and $T = 30$ years only **3** remain certified positive (Australia, Spain, United States), **13** sit in the ambiguous insufficient-evidence band, and **0** are certified negative.
- **Legislated instruments and rate-versus-base leakage:** An identical $+1.0$~pp five-year rise in realized tax-to-GDP changes GDP by **$-0.79\%$** (revenue **$+1.99\%$**) under direct taxes versus **$-7.54\%$** (revenue **$-4.91\%$**) under indirect/VAT hikes. Over 2001–2014, corporate base broadening raises own CIT/GDP ($+0.65$~pp at $h=1$, $+0.72$~pp at $h=3$), whereas statutory CIT rate hikes yield $-0.32$~pp at $h=1$ ($p_{\mathrm{diff}} = 0.03$).

## Repository Layout

```text
laffer-curve/
├── data/
│   ├── raw/manifest.json         # Cryptographic provenance (SHA-256, URLs, timestamps)
│   └── processed/                # Harmonized OECD-38, core-16, U.S. Ramey panels + audit
├── results/                      # LP, nested cut-Bayes, fiscal-capacity, instrument & OOS JSON/NPZ
├── scripts/
│   ├── fetch_data.py             # Live public API / DOI downloader
│   ├── build_panel.py            # Panel builder & QC audit
│   └── run_all.py                # Parallel NUTS & simulation runner
├── src/laffer_curve/             # Modular Python package (incl. fiscal_capacity.py)
└── tests/                        # Unit & data-integrity tests (13 pytest tests)
```

## License

MIT License (code). Third-party public datasets remain subject to the terms of their respective institutional providers.
