# Beyond the Laffer Curve

Companion code, data-fetching pipeline, and reproducible empirical results for:

> **Beyond the Laffer Curve: Causal Identification of Long-Run Fiscal Capacity and Economic Prosperity**  
> Aurélien Pélissier (`aurelien.pelissier.38@gmail.com`)

Companion LaTeX manuscript repository: [`Aurelien-Pelissier/laffer-curve-latex`](https://github.com/Aurelien-Pelissier/laffer-curve-latex)

## Overview

Rather than compressing long-run taxation into a single static Laffer peak, this repository implements two primary contributions across 16 core OECD economies (1970–2023, inside a harmonized 38-country OECD panel spanning 1965–2023):

1. **Progressive three-tier identification-robust certification of fiscal capacity:**
   - **Tier 1 (Empirical, $T \le 10$):** Direct cumulative discounted marginal revenue $\mathcal{D}_T$ without specifying a Laffer curve or dividing by tax pass-through, paired with Jordà–Taylor (2016) doubly robust IPWRA, Webb (2023) 6-point wild-cluster bootstrap ($G = 16$, reporting frequentist sign frequencies $\hat{f}_+$), Cinelli–Hazlett (2020) & Rambachan–Roth (2023) confounding sensitivity bounds, and weak-identification-robust Fieller (1954) local linearized break-even ratio sets.
   - **Tier 2 (Structural):** Exact Plummer (2015) nested cut-Bayes dynamical model with unit-area geometric fiscal memory, jointly sampling an **unrestricted** latent 7-horizon tax-to-GDP pass-through path (`fs_mode="joint_unrestricted"`, zero artificial floor) inside an empirical Ledoit–Wolf (2004) $35 \times 35$ joint covariance across $(\tau, K, A, H, L)$ (including exact separate Adler et al. 2024 IMF `Tax` shocks controlling for `Spend` inside $\mathcal{M}_{\mathrm{core}}$), paired with sufficient identification and non-identification results (Prop. 4), unmediated direct shock sensitivity ($\zeta \in [0, 0.5]$), Webb-bootstrapped ($B = 1{,}999$) McKay–Wolf (2023) counterfactuals, and a Tier-1-comparable structural revenue PPC.
   - **Tier 3 (Robust):** Joint Giacomini–Kitagawa (2021) probability bounds across core causal models $\mathcal{M}_{\mathrm{core}}$, exact global Dinkelbach (1967) parametric fractional programming bounds over the entire continuous post-year-10 continuation box $\mathcal{K}$ (19,200 draw-country checks, tolerance $10^{-12}$), and unmediated direct shock shares $\mathcal{Z} = [0, 0.30]$, evaluated at decision thresholds $\alpha \in \{0.80, 0.90\}$.
2. **Dynamic revenue-recycling envelope theory (Proposition 2) and unit-area timing reversal (Proposition 3):** Grid-verified global uniform Banach contraction bound ($\overline{L}_{\sup} = 0.193 < 1$ even at $\varphi_{\mathrm{inv}} = 1$, explicit $B_t = 0$ constant-map branch $\overline{L}_{\sup} = 0$, residual $< 8 \times 10^{-14}$) on an explicit Young-inequality compact invariant interval $[\underline{K}_t, K_{\max,t}]$, independent $A_t \ge 0$ strict-convexity uniqueness, strictly self-financed recycling interval audit (zero external financing needed at peak for all $\varphi_{\mathrm{inv}} \in [0, 1]$), signed intertemporal timing covariance $\mathcal{C}_T$, three-fixed-point non-uniqueness counterexample, plus Proposition 3 stating explicit strict log-supermodularity conditions separating identical limiting annual peaks (`26.32%`) from infinite-horizon discounted PV peaks (`26.68%` vs. `28.74%`).

Key components:
- **`scripts/fetch_data.py`** — Downloads all public datasets directly from official APIs/DOIs with cryptographic SHA-256 checksums written to `data/raw/manifest.json`:
  - Penn World Table 11.0 (`doi:10.34894/FABVLR`, 1950–2023)
  - OECD Revenue Statistics (`DF_RSOECD`, 1965–2024)
  - OECD Statutory Tax Rates (2000–2025): combined CIT (`DF_CIT`), average/marginal combined PIT+SSC (`DF_PIT_AV_COMB`, `DF_PIT_MR`), and top statutory rates (`DF_PIT_TOP_EARN_THRESH`)
  - Tax Foundation historical combined statutory CIT rates (1980–2023; overlap $r = 0.9967$, median $|\Delta| = 0.000$~pp vs. OECD)
  - OECD MSTI (`DF_MSTI`, 1981–2024) and COFOG Table 11 (`DF_TABLE11`, 1970–2024)
  - IMF DataMapper API (WEO & Public Finances in Modern History, 1950–2024, 219 economies) and World Bank WDI API v2 (incl. pure central-government tax revenue `GC.TAX.TOTL.GD.ZS` in 192 countries & natural-resource rents `NY.GDP.TOTL.RT.ZS`)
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
- **`src/laffer_curve/bayesian_model.py`** — Exact two-stage nested cut-Bayes NUTS sampler in JAX + NumPyro with unrestricted latent first stage ($K = 128$ primary + `causal_adler_exact` + $K \in \{24, 64, 128, 200\}$ outer audit + multi-outer-draw 4-chain conditional diagnostics; **0 divergences** across all **41 models**: 23 full-sample $\hat{R}_{\max} \le 1.0097$, 18 OOS $\hat{R}_{\max} \le 1.0080$).
- **`src/laffer_curve/fiscal_capacity.py`** — Decoupled concave public capital feedback ($\hat{\eta}_G = 0.164$), boundary curve-shape audit, five post-year-10 continuation classes, three-tier progressive certification, full $108 \times 108$ joint legislated portfolios (plus hike-only $u_k \ge 0$ and VAT-cut damping $\omega_{\mathrm{cut}}$), and illustrative four-objective optima.
- **`src/laffer_curve/foundational_audits.py` & `scripts/run_foundational_audits.py`** — Unmediated direct shock sensitivity ($\zeta \in [0, 0.5]$), empirical McKay–Wolf (2023) multi-shock permanent-path counterfactual, Tier-1-comparable structural revenue PPC, formal admissible continuation class $\mathcal{K}$ probe audit (3,200 probes), Cinelli–Hazlett (2020) & Rambachan–Roth (2023) confounding bounds, formal CIT pre/post-2000 triple-difference test, Végh–Vuletin (2015) PIT/VAT splits, leave-USA-out check, and external international validation (Gunter et al. 2021 53-country VAT, IMF OECD-17, EU-12), saved to `results/foundational_audits.json`.
- **`src/laffer_curve/imf_global_validation.py` & `scripts/run_imf_global_validation.py`** — Parses official WP/24/210 (`Table_A1` + `Table_A2`, exact `Tax`/`Spend`) and IMF GFA WP/26/221 (142 countries, 1990–2019, incl. QC audit of 133 sign-inverted LLM rows, bridge calibration, AE/EM/LIC/non-Europe splits, initial revenue $\ge 30\%$ vs. $<30\%$ nonlinearity, hike-vs-cut asymmetry, and 6-way robustness), saved to `results/imf_global_validation.json`.
- **`scripts/run_final_consolidation.py`** — Exact core-16 `causal_adler_exact` NUTS estimation, matched-sample proxy reconciliation, independent 5-model reproducibility audit (bit-for-bit match), joint $(m, K, \zeta)$ exact Dinkelbach (1967) certification, Webb-bootstrapped McKay–Wolf ($B = 1{,}999$), sign-realigned GFA primary + 133-row quote audit + WDI pure-tax & non-resource harmonization, and strictly self-financed recycling interval audit, saved to `results/final_consolidation.json`.
- **`scripts/fetch_welfare_data.py`** — Fetches real OECD SDMX & World Bank WDI/WGI distributional, household income, balance-sheet, and governance datasets (`OECD IDD`, `EGDNA` 5-quintile income & consumption incl. social transfers in kind `D63`, `NAAG` `B6N_R`/`B7N_R`, `Table 14`, `Table 9B` balance sheets `N11N`, `SOCX`, WDI quintiles/health/education/homicide, WGI `source=3` `GOV_WGI_*`), logging exact URLs, row counts, and SHA-256 hashes in `data/raw/manifest_welfare.json`.
- **`src/laffer_curve/prosperity_welfare.py` & `scripts/run_prosperity_welfare.py`** — Extends the analysis beyond revenue to five economic objectives (fiscal capacity, economic output, material prosperity, 5-quintile Saez–Stantcheva social welfare, and fiscal sustainability): separate PIM vs. OECD Table 9B public/private capital stocks, extended jointly-estimated tax & disaggregated spending LPs (incl. ordinary vs. adjusted disposable income and Gunter-53 quarterly VAT consumption/investment), non-divisive local MVPF break-even welfare criterion $\Delta W_{k,T}(v) = v\mathcal{D}_{k,T} - \mathcal{C}_{k,T}$ with exact Fieller 90% sets vs. Hendren & Sprung-Keyser (2020) benchmarks, vectorized 5-asset public-service dynamical system across aggregate (`K_tot`) and direct/broad-base (`K_dir`) tax kernels, joint `(u*, G*)` portfolio & budget-neutral double-dividend optimization, and Three-Tier Welfare Certification across $\mathcal{M}_{\mathrm{core}} \times \mathcal{K} \times \mathcal{N}$, saved to `results/prosperity_welfare.json`.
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

# 3. Run unit and data-integrity tests (35 tests)
.venv/bin/pytest -q

# 4. Run full 41-model pipeline (23 full-sample + 18 OOS/nested-CV/transfer models)
XLA_FLAGS="--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false" \
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u scripts/run_all.py

# 5. Run foundational audits, global IMF validation, final consolidation & prosperity/MVPF suite
.venv/bin/python -u scripts/run_foundational_audits.py
.venv/bin/python -u scripts/run_imf_global_validation.py
.venv/bin/python -u scripts/run_final_consolidation.py
.venv/bin/python -u scripts/fetch_welfare_data.py
.venv/bin/python -u scripts/run_prosperity_welfare.py
```

## Summary of Main Empirical Results

| Specification ($\varphi = 0$) | $\tau^*_1$ | $\tau^*_5$ | $\tau^*_{10}$ | $\tau^*_{30}$ [90% CI] | Cens.\ at 80% | $\mathbb{P}(\tau^*_{30} < \tau^*_1)$ |
|---|---:|---:|---:|---:|---:|---:|
| Primary ($K=128$, unrestr.\ $35{\times}35$) | 75.0% | 46.5% | 39.0% | 37.5% [26.0, >80] | 6.2% | 0.931 |
| Exact Adler et al. 2024 (`causal_adler_exact`) | 63.0% | 39.5% | 34.0% | 35.0% [24.5, >80] | 5.3% | 0.929 |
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
- **Progressive disappearance of certainty (headline result, $T = 30$):** Tier 2 primary certifies `4+/10?/2-` ($\alpha = 0.80$); Tier 3 across the exact five-model core $\mathcal{M}_{\mathrm{core}}$ (replacing the noisy proxy with `causal_adler_exact`) certifies **`4+/12?/0-`** (`AUS, ESP, GBR, USA`) at $\alpha = 0.80$ and **`1+/15?/0-`** (`AUS` only) at $\alpha = 0.90$; adding exact global Dinkelbach (1967) continuation bounds over $\mathcal{K}$ (`19,200` checks; `IRL` `9/1,200` negative-margin draws have interior gap `2.6e-5`, zero probability shift) yields **`1+/15?/0-`** (`AUS [0.883, 0.999]`) at $\alpha = 0.80$ and **`0+/16?/0-`** at $\alpha = 0.90$ (and `0+/16?/0-` at both thresholds across $\mathcal{M}_{\mathrm{wide}} \times \mathcal{K}$). Adding unmediated direct shock share $\mathcal{Z} = [0, 0.30]$ raises every upper bound $\overline{P}_i$ to `0.954–1.000`. Zero economies are certified past peak.
- **Unrestricted first-stage pass-through & bootstrapped McKay–Wolf (2023):** Dropping artificial lower bounds moves U.S. Romer–Romer from `76.0%` (`0.30` pp floor) down to **`40.5%`** (24.2% censored), matching the exact core OECD-16 span (`35.0–43.5%`, mixture `37.5% [26.0, >80]`, `6.6%` cens). Outer-draw audit across $K \in \{24, 64, 128, 200\}$ stays within `36.5–38.0%`. Independent re-estimation of 5 core comparison models reproduces every $\tau^*_{30}$ median bit-for-bit. A three-shock McKay–Wolf (2023) counterfactual (`cond = 5.75`, `R^2 = 0.893`) implies point 10-year break-even **`36.3–37.3%`**, while synchronized Webb wild-cluster bootstrapping ($B = 1{,}999$, re-estimating both $\Theta^{(b)}$ and $\mathbf{w}^{(b)}$) yields median `48.7%` and conditional 90% CI `[18.7%, 279.9%]` at $\lambda = 0.01$.
- **Dynamic envelope invariance (Prop. 2) & timing reversal (Prop. 3):** Under balanced-growth OECD parameters, revenue-funded concave public capital ($K^G_t$) satisfies a grid-verified global uniform Banach contraction ($\overline{L}_{\sup} = 0.193 < 1$ at $\varphi_{\mathrm{inv}} = 1$, `0.0` at $\varphi_{\mathrm{inv}} = 0$, $0.014$ at $0.074$) and shifts pooled median $\tau^*_{30}$ by **`+0.5 pp`** (`37.5% → 38.0%`, vs. `66.8%` rate-indexed linear; deterministic median kernel `+1.0 pp`, `37.5% → 38.5%`, with every peak strictly interior to the self-financed non-floor-binding interval!). High-tilt stress calibration shifts `+4.98 pp`. In Prop. 3 (anchored at $\tau_0 = 38\%$, strict weighting margin $\ge +0.502$ on `[20%, 45%]`), static `55.56%` and limiting annual `26.32%` peaks coincide, while `T=10` flips (`27.96%` vs. `38.19%`) and discounted PV∞ peaks stay distinct (`26.68%` vs. `28.74%`, `+2.05 pp`).
- **Global VAT external validation, CIT break test & $108 \times 108$ portfolios:** In Gunter et al. (2021, 53 countries), a `+1 pp` exogenous VAT rate hike contracts real GDP by **`-0.92% ± 0.37%`** at 12 quarters (`p = 0.013`; Europe `-1.10%` vs. non-Europe `-0.69%`; initial VAT `≥19%`: `-2.17%` vs. `<19%`: `-0.18%`), while annualized OECD-32 real tax revenue stays flat (`D_8 = +1.88% [-9.1, +12.5]`). IMF OECD-17 (+NLD) and EU-12 separate `TAX` confirm positive `T=1` revenue (`+1.00%`, `+2.21%`) turning ambiguous by `T=10`. A formal pre/post-2000 CIT triple-difference detects a break at `h=0–3` (`+1.29` to `+1.55 pp`, `p_w ≤ 0.037`, suggestive historical heterogeneity on 13 post-2000 rate episodes). Full $108 \times 108$ joint portfolios preserve a leftward shift even under hike-only constraints (`+2.07% → +1.00% → +0.62%`).

- **Official IMF WP/24/210 (31 countries) & sign-realigned GFA WP/26/221 (142 countries) with pure-tax harmonization:** Matched-sample core-16 replacement of the total-consolidation proxy (`imf_ext`) with exact separate `Tax` shocks in Adler et al. (2024) lifts `h=10` pass-through by `+1.07 pp` (`-0.41 → +0.66 pp`) and $\mathcal{D}_{10}$ by `+6.15 pp` (`-13.46% → -7.31%`, ambiguous; OECD-17 `+0.35% [-12.7, +13.4]`, Fieller `38.2%`); LAC-14 (`69` tax shocks) shows $\mathcal{D}_{10} = -19.8\%$ on IMF total rev vs. `+3.01% [-32.8, +39.0]` on WDI pure tax. In IMF GFA (1990–2019, primary sign-realigned `qc_flip_133` after quote audit found `107/133 = 80.5%` explicit tax-cut terms; global `SD = 3.13`, within-group `AE 3.52, EM 3.21, LIC 2.70`), Advanced Economies (`G=33`) show ambiguous $\mathcal{D}_{10}$ across general-gov rev (`+2.53%`), OECD tax (`+1.94%`), and WDI pure tax (`-1.66%`), whereas Emerging Markets (`G=59`) gain strongly (`+18.82%` total rev; `+13.61%` WDI pure tax; `+12.51%` non-resource). Non-resource global (`G=88`) gives `+10.34%` total rev / `+5.45%` WDI pure tax. Both initial revenue `≥30% vs <30%` (`p_w = 0.001` at `h=0`, `0.023` at `h=10`) and WDI pure tax `≥20% vs <20%` (`p_w = 0.003–0.032` at every horizon) exhibit sharp nonlinearity.
- **Economic prosperity, MVPF break-even & distribution-aware social welfare (`results/prosperity_welfare.json`):** In-kind public health and education services (`D63`) cushion over half of the 10-year household disposable-income decline after narrative tax hikes (`-2.33%` ordinary `B6N_R` vs. `-1.12%` adjusted `B7N_R`) and sharply compress `Q5/Q1` inequality across all 10 direct OECD `EGDNA` economies (e.g., USA `20.30× → 15.82× → 5.33×`, France `9.63× → 4.04× → 2.34×`, Sweden `11.19× → 5.28× → 2.70×`). Local MVPF break-even $v^*$ for aggregate tax hikes is `1.46` (`[1.06, 2.33]`) on the Tier-1 bridge (`2.32 [1.55, 4.66]` utilitarian envelope in the joint panel) at $T=1$ and becomes disjoint-unbounded by $T=5$–$10$, whereas PIT ($T=10$ $\mathbb{P}(\Delta W>0) = 0.812$ at $v=2$, $0.869$ at $v=5$) and property taxes ($T=5$ $v^*_{\mathrm{env}} = 0.60 [0.37, 1.46]$) achieve much lower thresholds. Over 30 years, pooled utilitarian welfare peaks at `16.0% [13.0, 21.0]` (`19.0%` inequality-averse) under the aggregate consolidation kernel vs. **`29.5% [24.0, 37.0]`** (**`35.0% [27.9, 45.0]`** inequality-averse) under the empirical direct/broad-base tax kernel (`0.420×`). Tier-3 welfare certification across $\mathcal{M}_{\mathrm{core}} \times \mathcal{K} \times \mathcal{N}$ moves country verdicts from `0+/3?/13-` (Tier 2) to **`0+/15?/1-`** (Belgium only at $\alpha=0.80$), while budget-neutral reallocation from core government consumption to education and infrastructure (`+0.37%` CEV) is **`robustly_enhancing` (`[1.000, 1.000]`)** across every model, MVPF tier, and normative stance.

*Note on third-party data provenance:* Official IMF archives for WP/24/210 (`wp24210.zip`) and GFA WP/26/221 (`GFApubcsv.zip`, `gfa_codebook.xlsx`) return HTTP 403/405 to automated non-browser clients; they were downloaded via browser from their official IMF URLs and verified byte-for-byte via ZIP CRC and SHA-256 checksums logged in `data/raw/manifest.json` (`24` total entries). Raw measure-level files from Dabla-Norris & Lima (2023, *European Economic Review* 153, 104399) have no publicly posted replication archive across publisher, IMF, or open scholarly repositories.

## Repository Layout

```text
laffer-curve/
├── data/
│   ├── raw/manifest.json         # Cryptographic provenance (SHA-256, URLs, timestamps; 24 entries)
│   ├── raw/manifest_welfare.json # Provenance for OECD EGDNA/IDD/NAAG/T14/T9B/SOCX & WDI/WGI (9 entries)
│   └── processed/                # Harmonized OECD-38, core-16, U.S. panels + audit
├── results/                      # 21 verified JSON/NPZ outputs (incl. prosperity_welfare.json)
├── scripts/
│   ├── fetch_data.py             # Live public API / DOI downloader
│   ├── fetch_welfare_data.py     # OECD SDMX & World Bank WDI/WGI welfare data downloader
│   ├── build_panel.py            # Panel builder & QC audit
│   ├── run_all.py                # Parallel NUTS & simulation runner (--resume)
│   ├── run_foundational_audits.py # Foundational audits & 53-country VAT validation
│   ├── run_imf_global_validation.py # IMF WP/24/210 (31 ctry) & GFA WP/26/221 (142 ctry)
│   ├── run_final_consolidation.py # Exact Adler NUTS, Dinkelbach bounds, WDI pure tax & MW bootstrap
│   └── run_prosperity_welfare.py # 5-objective prosperity, MVPF & joint (u*, G*) optimization runner
├── src/laffer_curve/             # Modular Python package (incl. prosperity_welfare.py)
└── tests/                        # Unit & data-integrity tests (35 pytest tests)
```

## License

MIT License (code). Third-party public datasets remain subject to the terms of their respective institutional providers.
