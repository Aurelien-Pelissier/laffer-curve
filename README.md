# Beyond the Laffer Curve

Companion code, data-fetching pipeline, and reproducible empirical results for:

> **Beyond the Laffer Curve: Causal Identification of Long-Run Fiscal Capacity**  
> Aurélien Pélissier (`aurelien.pelissier.38@gmail.com`)

Companion LaTeX manuscript repository: [`Aurelien-Pelissier/laffer-curve-latex`](https://github.com/Aurelien-Pelissier/laffer-curve-latex)

## Overview

Rather than compressing long-run taxation into a single static Laffer peak, this repository implements two primary contributions across 16 core OECD economies (1970–2023, inside a harmonized 38-country OECD panel spanning 1965–2023):

1. **Progressive three-tier identification-robust certification of fiscal capacity:**
   - **Tier 1 (Empirical, $T \le 10$):** Direct cumulative discounted marginal revenue $\mathcal{D}_T$ without specifying a Laffer curve or dividing by tax pass-through, paired with Jordà–Taylor (2016) doubly robust IPWRA, Webb (2023) 6-point wild-cluster bootstrap ($G = 16$), and weak-identification-robust Fieller (1954) ratio confidence sets.
   - **Tier 2 (Structural):** Exact Plummer (2015) nested cut-Bayes dynamical model with unit-area geometric fiscal memory, jointly sampling an **unrestricted** latent 7-horizon tax-to-GDP pass-through path (`fs_mode="joint_unrestricted"`, zero artificial floor) inside an empirical Ledoit–Wolf (2004) $35 \times 35$ joint covariance across $(\tau, K, A, H, L)$.
   - **Tier 3 (Robust):** Giacomini–Kitagawa (2021) probability bounds across credible causal models **and** five partially identified post-year-10 continuation classes, evaluated at decision thresholds $\alpha \in \{0.80, 0.90\}$.
2. **Dynamic revenue-recycling envelope theory (Proposition 2) and pure timing memory reversal (Proposition 3):** Exact period-by-period Banach contraction solver ($L_t < 1$, residual $< 3 \times 10^{-14}$) for revenue-funded concave public capital $K^G_t$, plus finite-horizon MVT / Cauchy–Schwarz bounds and high-tilt breakdown stress tests.

Key components:
- **`scripts/fetch_data.py`** — Downloads all public datasets directly from official APIs/DOIs with cryptographic SHA-256 checksums written to `data/raw/manifest.json`:
  - Penn World Table 11.0 (`doi:10.34894/FABVLR`, 1950–2023)
  - OECD Revenue Statistics (`DF_RSOECD`, 1965–2024)
  - OECD Statutory Tax Rates (2000–2025): combined CIT (`DF_CIT`), average/marginal combined PIT+SSC (`DF_PIT_AV_COMB`, `DF_PIT_MR`), and top statutory rates (`DF_PIT_TOP_EARN_THRESH`)
  - Tax Foundation historical combined statutory CIT rates (1980–2023; overlap $r = 0.9967$, median $|\Delta| = 0.000$~pp vs. OECD)
  - OECD MSTI (`DF_MSTI`, 1981–2024) and COFOG Table 11 (`DF_TABLE11`, 1970–2024)
  - IMF DataMapper API (WEO & Public Finances in Modern History, 1950–2024) and World Bank WDI API v2
  - Alesina, Favero & Giavazzi (2019) narrative fiscal plans (`doi:10.7910/DVN/J104NQ`, 16 OECD countries, 1978–2014)
  - Extended IMF action-based consolidation panel (1978–2020, Heimberger & Matzner 2026)
  - U.S. Romer & Romer (2010) / Ramey (2016) narrative tax shocks (1945–2007)
  - U.S. Mertens & Ravn (2013, *AER*) quarterly personal vs. corporate income tax shocks (1950Q1–2006Q4)
  - U.S. Mertens & Montiel Olea (2018, *QJE*) annual direct marginal-rate vs. non-marginal/base liability shocks (1946–2012, scaled by lagged U.S. nominal GDP)
- **`scripts/build_panel.py` & `src/laffer_curve/data.py`** — Harmonizes raw downloads into balanced panels (`data/processed/`), splices Tax Foundation + OECD statutory CIT (`stat_cit_rate_hist`, 7.1% missing over 1978–2019), and writes `data/processed/data_audit.json`.
- **`src/laffer_curve/theory.py`** — Analytical verifiers for the dynamic Laffer FOC, Banach contraction public-capital solver (`brentq`), Proposition 2 dynamic sensitivity bounds, Milgrom–Shannon strict single-crossing monotonicity, and unit-area (Prop. 3) / unnormalized (Prop. S1) memory-reversal witnesses.
- **`src/laffer_curve/local_projections.py`** — Pre-trend-controlled Jordà (2005) panel LPs across $(K, A, H, L)$ with Driscoll–Kraay and clustered SEs, empirical Ledoit–Wolf shrunk $35 \times 35$ joint first-stage+factor covariances, six-dimension regime-memory diagnostics, and statutory rate-versus-base checks.
- **`src/laffer_curve/econometric_audits.py`** — Webb (2023) 6-point wild-cluster bootstrap, exact Fieller (1954) ratio confidence sets, Jordà–Taylor (2016) IPWRA (continuous IPTW + binary AIPW), direct empirical $\mathcal{D}_T$ (pooled + country EB), strictly non-overlapping pre-trends ($t-7 \to t-4$), extended 1981–2014 CIT & MR2013/MMO2018 narrative checks, full $108 \times 108$ simultaneous cross-instrument covariance, and causal real interest-rate LPs.
- **`src/laffer_curve/bayesian_model.py`** — Exact two-stage nested cut-Bayes NUTS sampler in JAX + NumPyro with unrestricted latent first stage ($K = 128$ primary + $K \in \{24, 64, 128, 200\}$ outer audit + multi-outer-draw 4-chain conditional diagnostics; **0 divergences** across all **40 models**: 22 full-sample $\hat{R}_{\max} \le 1.0097$, 18 OOS $\hat{R}_{\max} \le 1.0080$).
- **`src/laffer_curve/fiscal_capacity.py`** — Decoupled concave public capital feedback ($\hat{\eta}_G = 0.164$), boundary curve-shape audit, five post-year-10 continuation classes, three-tier progressive certification, full $108 \times 108$ joint legislated portfolios (plus hike-only $u_k \ge 0$ and VAT-cut damping $\omega_{\mathrm{cut}}$), and illustrative four-objective optima.
- **`scripts/run_all.py`** — Parallelized master pipeline (supports `--resume` checkpointing) reproducing all 17 files in `results/`.

## Quick Start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# 1. Fetch raw public datasets (writes data/raw/manifest.json with SHA-256 hashes)
.venv/bin/python scripts/fetch_data.py

# 2. Harmonize panels and run missingness/outlier audit
.venv/bin/python scripts/build_panel.py

# 3. Run unit and data-integrity tests (18 tests)
.venv/bin/pytest -q

# 4. Run full 40-model pipeline (22 full-sample + 18 OOS/nested-CV/transfer models)
XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u scripts/run_all.py
```

## Summary of Main Empirical Results

| Specification ($\varphi = 0$) | $\tau^*_1$ | $\tau^*_5$ | $\tau^*_{10}$ | $\tau^*_{30}$ [90% CI] | Cens.\ at 80% | $\mathbb{P}(\tau^*_{30} < \tau^*_1)$ |
|---|---:|---:|---:|---:|---:|---:|
| Primary ($K=128$, unrestr.\ $35{\times}35$) | 75.0% | 46.5% | 39.0% | 37.5% [26.0, >80] | 6.2% | 0.931 |
| AFG floored ($\ge 0.20$~pp ablation) | >80% | 49.0% | 40.5% | 37.0% [25.0, >80] | 6.3% | 0.933 |
| Log-linear (`causal_aug_linear`) | >80% | 50.0% | 39.5% | 37.5% [23.5, >80] | 9.9% | 0.897 |
| Neoclassical wedge (`causal_aug_wedge`) | 58.5% | 43.5% | 38.5% | 37.5% [27.0, 61.5] | 3.1% | 0.941 |
| Minimal-control AFG (`causal_base_afg`) | 71.5% | 44.0% | 37.5% | 36.5% [26.0, 71.0] | 4.4% | 0.951 |
| Unanticipated AFG (`causal_unantic`) | 75.5% | 47.0% | 39.5% | 38.0% [26.0, >80] | 7.0% | 0.925 |
| Extended IMF 1978–2019 (unrestr.) | 63.0% | 40.5% | 34.5% | 34.5% [21.0, >80] | 10.8% | 0.877 |
| U.S. Romer–Romer 1951–2007 (unrestr.) | >80% | 57.5% | 42.5% | 40.5% [22.0, >80] | 24.2% | 0.743 |
| Shrunk memory ($0.35\times$, nested CV*) | >80% | 55.5% | 47.0% | 40.0% [27.5, 75.5] | 4.5% | 0.947 |
| Markov, no memory (`causal_aug_markov`) | >80% | 74.0% | 63.5% | 43.5% [27.5, >80] | 9.8% | 0.900 |
| Observational only (`obs_only_memory`) | >80% | >80% | >80% | 63.5% [49.0, >80] | 11.5% | 0.885 |

Additional headline findings:
- **Unrestricted first-stage pass-through:** Dropping artificial lower bounds moves U.S. Romer–Romer from `76.0%` (48.3% censored under a `0.30` pp floor) down to **`40.5%`** (24.2% censored), matching the core OECD-16 span (`34.5–43.5%`). Outer-draw audit across $K \in \{24, 64, 128, 200\}$ stays within `36.5–38.0%`.
- **Dynamic envelope invariance (Prop. 2):** Financing concave public capital ($K^G_t$) strictly from *realized* incremental revenue shifts $\tau^*_{30}$ by just **`+0.5 pp`** (**`37.5% → 38.0%`** across $\varphi_{\mathrm{inv}} \in [0, 1]$, $L_{\max} = 0.405 < 1$), compared with `37.5% → 66.8%` under rate-indexed linear recycling; under a capital-scarce high-tilt stress calibration, intertemporal timing covariance shifts $\tau^*_{30}$ by `+4.98 pp` (within the theorem's MVT bound `6.07 pp`).
- **Progressive three-tier certification ($T = 30$):** Tier 2 primary certifies `4+/10?/2-` ($\alpha = 0.80$); Tier 3 across core five causal models certifies **`1+/15?/0-`** (United States `[0.81, 0.95]` only) at $\alpha = 0.80$ and **`0+/16?/0-`** at $\alpha = 0.90$; crossing with five post-year-10 continuations (`31.5%–58.0%` pooled) yields **`0+/16?/0-`** at both thresholds. Zero economies are certified past peak.
- **Extended narratives & $108 \times 108$ portfolios:** Post-2000 corporate rate-vs-base leakage (`p = 0.03` in 2001–2014, $n = 52$) attenuates over 1981–2014 (`p = 0.69`, $n = 130$). Mertens–Ravn (2013) and Mertens–Montiel Olea (2018) confirm fading own-revenue after U.S. marginal personal income tax-rate hikes. Full $108 \times 108$ joint portfolio optimization retains a leftward horizon shift even under strict hike-only constraints (`+2.07% → +1.00% → +0.62%` of GDP from $T=1$ to $T=10$).

*Note on third-party data availability:* Raw measure-level files from Dabla-Norris & Lima (2023) are not openly downloadable from public data repositories without restricted access; this repository therefore combines open-access Tax Foundation historical CIT rates (1980–2023) with Mertens & Ravn (2013) and Mertens & Montiel Olea (2018).

## Repository Layout

```text
laffer-curve/
├── data/
│   ├── raw/manifest.json         # Cryptographic provenance (SHA-256, URLs, timestamps)
│   └── processed/                # Harmonized OECD-38, core-16, U.S. panels + audit
├── results/                      # 17 verified JSON/NPZ outputs (incl. econometric_audits, three_tier_certification)
├── scripts/
│   ├── fetch_data.py             # Live public API / DOI downloader
│   ├── build_panel.py            # Panel builder & QC audit
│   └── run_all.py                # Parallel 40-model NUTS & simulation runner (--resume)
├── src/laffer_curve/             # Modular Python package (incl. econometric_audits.py)
└── tests/                        # Unit & data-integrity tests (18 pytest tests)
```

## License

MIT License (code). Third-party public datasets remain subject to the terms of their respective institutional providers.
