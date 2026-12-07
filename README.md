# Beyond the Laffer Curve

Companion code, data-fetching pipeline, and reproducible empirical results for:

> **Beyond the Laffer Curve: Causal Identification of Long-Run Fiscal Capacity**  
> Aurélien Pélissier (`aurelien.pelissier.38@gmail.com`)

Companion LaTeX manuscript repository: [`Aurelien-Pelissier/laffer-curve-latex`](https://github.com/Aurelien-Pelissier/laffer-curve-latex)

## Overview

Rather than compressing long-run taxation into a single static Laffer peak, this repository implements two primary contributions across 16 core OECD economies (1970–2023, inside a harmonized 38-country OECD panel spanning 1965–2023):

1. **Progressive three-tier identification-robust certification of fiscal capacity:**
   - **Tier 1 (Empirical, $T \le 10$):** Direct cumulative discounted marginal revenue $\mathcal{D}_T$ without specifying a Laffer curve or dividing by tax pass-through, paired with Jordà–Taylor (2016) doubly robust IPWRA, Webb (2023) 6-point wild-cluster bootstrap ($G = 16$, reporting frequentist sign frequencies $\hat{f}_+$), Cinelli–Hazlett (2020) & Rambachan–Roth (2023) confounding sensitivity bounds, and weak-identification-robust Fieller (1954) local linearized break-even ratio sets.
   - **Tier 2 (Structural):** Exact Plummer (2015) nested cut-Bayes dynamical model with unit-area geometric fiscal memory, jointly sampling an **unrestricted** latent 7-horizon tax-to-GDP pass-through path (`fs_mode="joint_unrestricted"`, zero artificial floor) inside an empirical Ledoit–Wolf (2004) $35 \times 35$ joint covariance across $(\tau, K, A, H, L)$, paired with an explicit Identification Proposition (Prop. 4), unmediated direct shock sensitivity ($\zeta \in [0, 0.5]$), empirical McKay–Wolf (2023) three-shock counterfactual, and a Tier-1-comparable structural revenue PPC.
   - **Tier 3 (Robust):** Giacomini–Kitagawa (2021) probability bounds across credible causal models **and** post-year-10 continuations (five representative scenarios plus a formal admissible functional class $\mathcal{K}$ checked over 3,200 interior and bang-bang probes), evaluated at decision thresholds $\alpha \in \{0.80, 0.90\}$.
2. **Dynamic revenue-recycling envelope theory (Proposition 2) and unit-area timing reversal (Proposition 3):** Global uniform Banach contraction bound ($\overline{L}_{\sup} = 0.193 < 1$ even at $\varphi_{\mathrm{inv}} = 1$, residual $< 8 \times 10^{-14}$) on an explicit Young-inequality compact invariant interval $[\underline{K}_t, K_{\max,t}]$, independent $A_t \ge 0$ strict-convexity uniqueness, investment-floor boundary audit, three-fixed-point non-uniqueness counterexample, plus Proposition 3 distinguishing identical limiting annual peaks (`26.32%`) from strictly separated infinite-horizon discounted PV peaks (`26.68%` vs. `28.74%`).

Key components:
- **`scripts/fetch_data.py`** — Downloads all public datasets directly from official APIs/DOIs with cryptographic SHA-256 checksums written to `data/raw/manifest.json`:
  - Penn World Table 11.0 (`doi:10.34894/FABVLR`, 1950–2023)
  - OECD Revenue Statistics (`DF_RSOECD`, 1965–2024)
  - OECD Statutory Tax Rates (2000–2025): combined CIT (`DF_CIT`), average/marginal combined PIT+SSC (`DF_PIT_AV_COMB`, `DF_PIT_MR`), and top statutory rates (`DF_PIT_TOP_EARN_THRESH`)
  - Tax Foundation historical combined statutory CIT rates (1980–2023; overlap $r = 0.9967$, median $|\Delta| = 0.000$~pp vs. OECD)
  - OECD MSTI (`DF_MSTI`, 1981–2024) and COFOG Table 11 (`DF_TABLE11`, 1970–2024)
  - IMF DataMapper API (WEO & Public Finances in Modern History, 1950–2024) and World Bank WDI API v2
  - Alesina, Favero & Giavazzi (2019) narrative fiscal plans (`doi:10.7910/DVN/J104NQ`, 16 OECD countries, 1978–2014)
  - Official Adler, Allen, Ganelli & Leigh (2024, IMF WP/24/210) 31-country action-based consolidation workbook (`Table_A1`: 17 OECD, 242 rows, 1978–2020; `Table_A2`: 14 LAC, 82 rows, 1989–2019; exact separate `Tax`/`Spend` % GDP)
  - Official IMF Global Fiscal Actions (GFA) dataset & 49-field codebook (Ahir et al., Oct 2026, IMF WP/26/221; 142 countries, 60,504 records; 138 matched to PWT 11.0, 117 to IMF DataMapper global revenue)
  - Extended IMF 17-country action-based proxy panel (`1978–2020`, incl. Netherlands) and 12-EU separate `TAX`/`SPEND` panel (`1980–2019`, Heimberger & Matzner 2026)
  - Gunter, Riera-Crichton, Végh & Vuletin (2021, *JIE*) 53-country quarterly global narrative VAT database (`1970Q1–2014Q4`, 99 VAT changes, 46 exogenous shocks, 32 current OECD economies)
  - Végh & Vuletin (2015, *AEJ:EP*) updated 76-country statutory top-PIT, CIT, and VAT rate panel (`1960–2023`)
  - U.S. Romer & Romer (2010) / Ramey (2016) narrative tax shocks (1945–2007)
  - U.S. Mertens & Ravn (2013, *AER*) quarterly personal vs. corporate income tax shocks (1950Q1–2006Q4)
  - U.S. Mertens & Montiel Olea (2018, *QJE*) annual direct marginal-rate vs. non-marginal/base liability shocks (1946–2012, scaled by lagged U.S. nominal GDP)
- **`scripts/build_panel.py` & `src/laffer_curve/data.py`** — Harmonizes raw downloads into balanced panels (`data/processed/`), splices Tax Foundation + OECD statutory CIT (`stat_cit_rate_hist`, 7.1% missing over 1978–2019), and writes `data/processed/data_audit.json`.
- **`src/laffer_curve/theory.py`** — Analytical verifiers for the dynamic Laffer FOC, Banach contraction public-capital solver (`brentq`), Proposition 2 dynamic sensitivity bounds, Milgrom–Shannon strict single-crossing monotonicity, and unit-area (Prop. 3) / unnormalized (Prop. S1) memory-reversal witnesses.
- **`src/laffer_curve/local_projections.py`** — Pre-trend-controlled Jordà (2005) panel LPs across $(K, A, H, L)$ with Driscoll–Kraay and clustered SEs, empirical Ledoit–Wolf shrunk $35 \times 35$ joint first-stage+factor covariances, six-dimension regime-memory diagnostics, and statutory rate-versus-base checks.
- **`src/laffer_curve/econometric_audits.py`** — Webb (2023) 6-point wild-cluster bootstrap, exact Fieller (1954) ratio confidence sets, Jordà–Taylor (2016) IPWRA (continuous IPTW + binary AIPW), direct empirical $\mathcal{D}_T$ (pooled + country EB), strictly non-overlapping pre-trends ($t-7 \to t-4$), extended 1981–2014 CIT & MR2013/MMO2018 narrative checks, full $108 \times 108$ simultaneous cross-instrument covariance, and causal real interest-rate LPs.
- **`src/laffer_curve/bayesian_model.py`** — Exact two-stage nested cut-Bayes NUTS sampler in JAX + NumPyro with unrestricted latent first stage ($K = 128$ primary + $K \in \{24, 64, 128, 200\}$ outer audit + multi-outer-draw 4-chain conditional diagnostics; **0 divergences** across all **40 models**: 22 full-sample $\hat{R}_{\max} \le 1.0097$, 18 OOS $\hat{R}_{\max} \le 1.0080$).
- **`src/laffer_curve/fiscal_capacity.py`** — Decoupled concave public capital feedback ($\hat{\eta}_G = 0.164$), boundary curve-shape audit, five post-year-10 continuation classes, three-tier progressive certification, full $108 \times 108$ joint legislated portfolios (plus hike-only $u_k \ge 0$ and VAT-cut damping $\omega_{\mathrm{cut}}$), and illustrative four-objective optima.
- **`src/laffer_curve/foundational_audits.py` & `scripts/run_foundational_audits.py`** — Unmediated direct shock sensitivity ($\zeta \in [0, 0.5]$), empirical McKay–Wolf (2023) multi-shock permanent-path counterfactual, Tier-1-comparable structural revenue PPC, formal admissible continuation class $\mathcal{K}$ probe audit (3,200 probes), Cinelli–Hazlett (2020) & Rambachan–Roth (2023) confounding bounds, formal CIT pre/post-2000 triple-difference test, Végh–Vuletin (2015) PIT/VAT splits, leave-USA-out check, and external international validation (Gunter et al. 2021 53-country VAT, IMF OECD-17, EU-12), saved to `results/foundational_audits.json`.
- **`src/laffer_curve/imf_global_validation.py` & `scripts/run_imf_global_validation.py`** — Parses official WP/24/210 (`Table_A1` + `Table_A2`, exact `Tax`/`Spend`) and IMF GFA WP/26/221 (142 countries, 1990–2019, incl. QC audit of 133 sign-inverted LLM rows, bridge calibration, AE/EM/LIC/non-Europe splits, initial revenue $\ge 30\%$ vs. $<30\%$ nonlinearity, hike-vs-cut asymmetry, and 6-way robustness), saved to `results/imf_global_validation.json`.
- **`scripts/run_all.py`** — Parallelized master pipeline (supports `--resume` checkpointing) reproducing all core files in `results/`.

## Quick Start

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# 1. Fetch raw public datasets (writes data/raw/manifest.json with SHA-256 hashes)
.venv/bin/python scripts/fetch_data.py

# 2. Harmonize panels and run missingness/outlier audit
.venv/bin/python scripts/build_panel.py

# 3. Run unit and data-integrity tests (26 tests)
.venv/bin/pytest -q

# 4. Run full 40-model pipeline (22 full-sample + 18 OOS/nested-CV/transfer models)
XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u scripts/run_all.py

# 5. Run foundational audits & global IMF external validations (~55s total)
.venv/bin/python -u scripts/run_foundational_audits.py
.venv/bin/python -u scripts/run_imf_global_validation.py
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
- **Progressive disappearance of certainty (headline result, $T = 30$):** Tier 2 primary certifies `4+/10?/2-` ($\alpha = 0.80$); Tier 3 across core five causal models certifies **`1+/15?/0-`** (United States `[0.81, 0.95]` only) at $\alpha = 0.80$ and **`0+/16?/0-`** at $\alpha = 0.90$; crossing with post-year-10 continuations (`31.5%–58.0%` pooled; verified over formal admissible class $\mathcal{K}$ with `0.000` probe violations) yields **`0+/16?/0-`** at both thresholds. Zero economies are certified past peak.
- **Unrestricted first-stage pass-through & McKay–Wolf (2023):** Dropping artificial lower bounds moves U.S. Romer–Romer from `76.0%` (`0.30` pp floor) down to **`40.5%`** (24.2% censored), matching the core OECD-16 span (`34.5–43.5%`). Outer-draw audit across $K \in \{24, 64, 128, 200\}$ stays within `36.5–38.0%`. A three-shock McKay–Wolf (2023) counterfactual targeting a permanent `+1.0 pp` tax-to-GDP path (`cond = 5.75`, `R^2 = 0.893`) implies 10-year local break-even ratios of **`36.3–37.3%`**; unmediated direct shock share $\zeta \in [0, 0.5]$ raises pooled $\tau^*_{30}$ from `37.5%` to `64.5%`.
- **Dynamic envelope invariance (Prop. 2) & timing reversal (Prop. 3):** Under balanced-growth OECD parameters, revenue-funded concave public capital ($K^G_t$) satisfies a **global uniform** Banach contraction ($\overline{L}_{\sup} = 0.193 < 1$ at $\varphi_{\mathrm{inv}} = 1$, $0.014$ and `0/4,681` floor cells at $\varphi_{\mathrm{inv}} = 0.074$) and shifts $\tau^*_{30}$ by **`+0.5 pp`** (`37.5% → 38.0%`, vs. `66.8%` rate-indexed linear), while a capital-scarce high-tilt calibration shifts `+4.98 pp`. In Prop. 3 (anchored at $\tau_0 = 38\%$), both economies share static `55.56%` and limiting annual `26.32%` peaks, yet flip at `T=10` (`27.96%` vs. `38.19%`) and keep distinct infinite-horizon discounted PV peaks (`26.68%` vs. `28.74%`, `+2.05 pp`).
- **Global VAT external validation, CIT break test & $108 \times 108$ portfolios:** In Gunter et al. (2021, 53 countries), a `+1 pp` exogenous VAT rate hike contracts real GDP by **`-0.92% ± 0.37%`** at 12 quarters (`p = 0.013`; Europe `-1.10%` vs. non-Europe `-0.69%`; initial VAT `≥19%`: `-2.17%` vs. `<19%`: `-0.18%`), while annualized OECD-32 real tax revenue stays flat (`D_8 = +1.88% [-9.1, +12.5]`). IMF OECD-17 (+NLD) and EU-12 separate `TAX` confirm positive `T=1` revenue (`+1.00%`, `+2.21%`) turning ambiguous by `T=10`. A formal pre/post-2000 CIT triple-difference detects a break at `h=0–3` (`+1.29` to `+1.55 pp`, `p_w ≤ 0.037`, suggestive historical heterogeneity on 13 post-2000 rate episodes). Full $108 \times 108$ joint portfolios preserve a leftward shift even under hike-only constraints (`+2.07% → +1.00% → +0.62%`).

- **Official IMF WP/24/210 (31 countries) & GFA WP/26/221 (142 countries) external validation:** Exact separate `Tax`/`Spend` in Adler et al. (2024) OECD-17 eliminates the proxy's negative pass-through artifact (`+0.44` to `+0.78 pp`, $p_w \le 0.034$), aligning closely with AFG ($\mathcal{D}_{10} = +0.35\%$ `[-12.7, +13.4]`, Fieller local break-even **`38.2%`** vs. AFG `35.5%`); LAC-14 (`69` tax shocks) shows wide ambiguity ($\mathcal{D}_{10} = -19.8\%$ `[-71.1, +32.3]`, entire-real-line Fieller sets) and milder short-run GDP loss (`h=1` diff `p_w = 0.018`). In IMF GFA (1990–2019, 138 countries in PWT / 117 in IMF rev, excluding 133 audited sign-inverted LLM rows out of 13,352 `Current` records), Advanced Economies (`G=33`) replicate contractionary GDP (`-0.49%` at `h=5`, `p_w=0.041`) and ambiguous revenue ($\mathcal{D}_{10} = +2.19\%$ `[-2.0, +6.4]`), Emerging Markets (`G=59`) gain strongly ($\mathcal{D}_{10} = +18.8\%$), LICs (`G=46`) are flat/noisy ($\mathcal{D}_{10} = -0.03\%$), and initial revenue-to-GDP `≥30%` vs. `<30%` exhibits a sharp nonlinearity (`p_w = 0.001` at `h=0,1`; `0.019` at `h=10`).

*Note on third-party data provenance:* Official IMF archives for WP/24/210 (`wp24210.zip`) and GFA WP/26/221 (`GFApubcsv.zip`, `gfa_codebook.xlsx`) return HTTP 403/405 to automated non-browser clients; they were downloaded via browser from their official IMF URLs and verified byte-for-byte via ZIP CRC and SHA-256 checksums logged in `data/raw/manifest.json` (`23` total entries). Raw measure-level files from Dabla-Norris & Lima (2023, *European Economic Review* 153, 104399) have no publicly posted replication archive across publisher, IMF, or open scholarly repositories.

## Repository Layout

```text
laffer-curve/
├── data/
│   ├── raw/manifest.json         # Cryptographic provenance (SHA-256, URLs, timestamps)
│   └── processed/                # Harmonized OECD-38, core-16, U.S. panels + audit
├── results/                      # 19 verified JSON/NPZ outputs (incl. imf_global_validation.json)
├── scripts/
│   ├── fetch_data.py             # Live public API / DOI downloader
│   ├── build_panel.py            # Panel builder & QC audit
│   ├── run_all.py                # Parallel 40-model NUTS & simulation runner (--resume)
│   ├── run_foundational_audits.py # Foundational audits & 53-country VAT validation
│   └── run_imf_global_validation.py # IMF WP/24/210 (31 ctry) & GFA WP/26/221 (142 ctry)
├── src/laffer_curve/             # Modular Python package (incl. imf_global_validation.py)
└── tests/                        # Unit & data-integrity tests (26 pytest tests)
```

## License

MIT License (code). Third-party public datasets remain subject to the terms of their respective institutional providers.
