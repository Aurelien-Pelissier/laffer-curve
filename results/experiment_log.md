> Historical notes from the earlier data release. See [the paper](../paper/main.pdf) for the refreshed estimates.

# Experiment Log — Beyond the Static Laffer Curve

## Contribution (one sentence)
We integrate narrative exogenous fiscal-reform shocks with a hierarchical, memory-dependent Bayesian dynamical model across 16 OECD economies (1970–2023) to reconstruct horizon-, spending-policy-, and instrument-specific Laffer surfaces with explicit posterior uncertainty.

## Data Sources & QC Audit
- **Penn World Table 11.0** (`doi:10.34894/FABVLR`, `pwt110.dta`, 1950–2023): real GDP (`rgdpna`), physical capital (`rnna`), TFP (`rtfpna`, `ctfp`), human capital (`hc`), employment (`emp`), average hours (`avh`), population (`pop`), labor share (`labsh`).
- **OECD Revenue Statistics** (`DF_RSOECD`, S13, 1965–2024): total tax revenue and categories `T_1000`–`T_6000` (% of GDP).
- **OECD Statutory Tax Rates** (`DF_CIT`, 2000–2025; `DF_PIT_AV_COMB`, 2000–2024).
- **OECD MSTI** (`DF_MSTI`, 1981–2024): GERD (`G`), BERD (`B`), higher-ed (`H`), government-performed (`GV`), government-funded (`G_FG`), business-funded (`G_FB`).
- **OECD COFOG Table 11** (`DF_TABLE11`, 1970–2024): `OTE` functional shares and `P51G` public investment (Canada absent from OECD consolidated `T1100` table; imputed using Anglo-Saxon peer mean `0.083` narrow public investment, `0.409` broad productive spending, explicitly flagged).
- **IMF DataMapper API** (1950–2025): `GGXWDG_NGDP`, `d`, `rev`, `exp`, `prim_exp`, `ie`, `pb`.
- **World Bank WDI** (1960–2024): R&D fallback, WIPO resident/non-resident patent applications, old-age dependency ratio, trade openness, CPI inflation, unemployment.
- **Narrative Exogenous Fiscal Shocks:**
  1. Alesina, Favero & Giavazzi (2019) via Gale, Berlin & Thorpe (2025), Harvard Dataverse `doi:10.7910/DVN/J104NQ`: 16 OECD countries, 1978–2014 (592 country-years; 199 non-zero tax shocks: 176 positive, 23 negative; 190 spending shocks). Exact sheet cross-check difference `0.0`.
  2. Extended IMF action-based consolidations (Adler et al. 2024 via Heimberger & Matzner 2026): 17 OECD countries, 1978–2020 (731 country-years).
  3. U.S. Romer & Romer (2010) / Ramey (2016) quarterly narrative tax shocks (1945–2007 annualized: 35 non-zero years, 18 tax-cut years, 17 tax-hike years).
- **Missingness & Outliers (core 16, 1970–2023, 864 country-years):** 0.0% missing on `y_pc`, `k_pc`, `rtfpna`, `hc`, `hours_pc`, `labsh`, `tax_total`, `tax_ssc`, `tax_goods`, `tax_property`, `debt_gdp`, `gov_exp_gdp`, `gov_int_gdp`; 2.2% on `tax_pit`/`tax_cit` (1.64% in 1978–2019); 12.8% on `rd_pct_gdp` (1978–2019). Flagged breaks: Ireland 2015 GDP jump (`+22.01%` log change) and Germany 1991 reunification (`+4.98%`).

## Experiments Run

### 1. Phase 1 Causal Feasibility Local Projections (`results/local_projections.json`)
- **First stage (`tax_gdp`):** `+0.63 (0.07)` at $h=0$, `+0.67 (0.10)` at $h=1$, `+0.53 (0.23)` at $h=5$, `+0.69 (0.33)` at $h=8$, `+0.72 (0.37)` at $h=10$.
- **Real GDP p.c. (`gdp_pc`):** `-0.48% (0.19)` at $h=0$, `-1.04% (0.31)` at $h=1$, `-1.57% (0.67)` at $h=3$, `-1.88% (1.09)` at $h=5$, `-2.34% (1.04)` at $h=8$, `-2.29% (0.97)` at $h=10$.
- **Raw empirical revenue reversal (`real_rev_pc`):** `+1.25% (0.18)` at $h=0$, `+0.74% (0.33)` at $h=1$, `+0.28% (0.42)` at $h=2$, `-0.59% (0.41)` at $h=3$, `-0.53% (0.44)` at $h=5$, `-0.40% (0.52)` at $h=8$, `-0.19% (0.53)` at $h=10$.
- **Innovation:** GERD peaks at `-0.08 pp (0.02)` at $h=5$ ($p<0.01$); BERD at `-0.06 pp (0.02)` at $h=5$ ($p<0.01$).
- **State-dependent curvature (`tax_total_l1` interaction, per +1 pp):** GDP `-0.29 (0.17)` at $h=8, 10$; real revenue `-0.46 (0.16)` at $h=8$ ($p<0.01$) and `-0.48 (0.12)` at $h=10$ ($p<0.01$).
- **Heterogeneity meta-analysis (DerSimonian–Laird, $k=16$):** GDP $h=1$: $I^2 = 53.4\%, Q = 32.21, p = 0.006$; $h=3$: $I^2 = 70.1\%, Q = 50.18, p < 10^{-4}$; $h=5$: $I^2 = 77.6\%, Q = 66.85, p < 10^{-4}$; TFP $h=5$: $I^2 = 83.5\%, Q = 91.10, p < 10^{-4}$.
- **Uncontrolled pre-trends ($h = -4$):** capital, TFP, tax/GDP, and real revenue are flat ($p \ge 0.12$); debt rises prior to consolidations (`-3.78 pp`, $p<0.01$, by design); GDP (`+0.98%`, $p=0.03$) and hours (`+1.18%`, $p<0.01$) show mild pre-consolidation deceleration, motivating our pre-trend-augmented control check (`-0.42%` to `-1.40%` on GDP).
- **Debt real interest-rate spread:** `+0.214 pp` (SE `0.071`, $n = 719$) per `+10 pp` debt above 60% of GDP (linear `+0.203 pp`, SE `0.075`).

### 2. Phase 2 Modular Cut-Bayes NUTS Suite (`results/model_summaries.json`, `results/laffer_comparison.json`)
- All 17 four-chain NUTS runs converged with `max R-hat` in `[1.0010, 1.0050]`, `min ESS` in `[1,161, 3,448]`, and `0` divergences.
- Naive joint likelihood pooling failed identification in our diagnostic pilot because 3,072 endogenous observational factor-years overwhelmed ~28 correlated narrative IRF moments (~100:1), motivating the modular cut-Bayes architecture.
- Pooled $\tau^*_{30}$ ($\phi_G = 0$):
  - `causal_memory_quad` (primary): `70.0%` ($T=1$) → `43.0%` ($T=5$) → `36.5%` ($T=10$) → `36.0%` ($T=30$, 90% CI `[25.0, 80.0]`), `P(tau*_30 < tau*_1) = 0.939`.
  - `causal_memory_linear`: `35.0%` `[22.5, 80.0]`, `P(left) = 0.921`.
  - `causal_memory_wedge`: `36.0%` `[27.5, 55.0]`, `P(left) = 0.961`.
  - `causal_markov`: `43.0%` `[28.5, 80.0]`, `P(left) = 0.924`.
  - `causal_aug_ctrl`: `47.5%` `[31.0, 80.0]`, `P(left) = 0.799`.
  - `causal_imf_ext`: `45.0%` `[25.0, 80.0]`, `P(left) = 0.778`.
  - `causal_us_rr`: `76.0%` `[34.5, 80.0]`, `P(left) = 0.507`.
  - `partial_pool_obs01`: `40.0%` `[29.0, 63.0]`.
  - `partial_pool_obs1`: `47.5%` `[38.5, 63.0]`.
  - `obs_only_memory`: `63.5%` (27.5 pp above primary).
- Spending recycling (`causal_memory_quad`, $T=30$): `36.0%` ($\phi_G=0$), `37.0%` (narrow pub. inv. `0.074`), `42.0%` (broad prod. `0.368`), `44.5%` ($\phi_G=0.50$), `58.0%` ($\phi_G=1.00$).
- Path-dependent memory overhang (`±3 pp` prior shock at $t=-1$, identical $Y_0=100, \tau_0=36\%$): year-10 revenue index `92.4 [88.5, 96.3]` vs `108.2 [103.8, 113.0]` (`gap = 15.85` index points).

### 3. Phase 3 Instrument Composition (`results/instrument_efficiency.json`)
- Direct vs indirect taxes (5-year discounted average per +1% GDP ex-ante shock): direct GDP `-0.68% [-1.43, +0.08]`, rev `+0.74%` (`P>0 = 0.86`); indirect/VAT GDP `-3.50% [-4.77, -2.21]`, rev `-1.97%` (`P>0 = 0.03`). Robust in pre-2008 (`1978–2007`) subsample.
- Own-category first-stage pass-through (5-year avg): PIT `0.62 [0.41, 0.85]`, Property `0.49 [0.27, 0.70]`, Goods/VAT `0.44 [0.28, 0.59]`, **CIT `0.10 [-0.16, 0.35]` (`P(leak > 50%) = 0.99`!)**.

### 4. Phase 4 Chronological OOS Validation (`results/oos_validation.json`)
- Train `1972–2007` (strictly in-sample LPs `1978–2007`), test `2008–2019` consolidation episodes (`afg_tax_total_imp >= 0.5%` GDP):
  - `h=1` ($n=26$): `causal_markov` RMSE `2.01` (bias `+0.16`), `obs_only` `2.30` (bias `-0.17`), `causal_memory_quad` `2.61` (bias `+0.31`).
  - `h=3` ($n=24$): `causal_markov` RMSE `2.80` (bias `+0.09`, LPD `-2.53`), `obs_only` `3.23` (bias `-0.58`, LPD `-2.72`), `causal_memory_quad` `4.37` (bias `+0.78`, LPD `-3.11`).
  - `h=5` ($n=22$): `causal_markov` RMSE `3.60` (bias `+0.28`, LPD `-2.76`), `obs_only` `3.75` (bias `-0.45`, LPD `-2.78`), `causal_memory_quad` `5.63` (bias `+1.11`, LPD `-3.23`).
- Negative bias (`y_true - y_pred < 0`) in `obs_only` indicates systematic under-prediction of austerity recessions; positive bias in `causal_memory_quad` indicates over-prediction because pre-2007 training shocks were larger than post-2007 shocks.

## Figures Generated
- `figures/fig1_causal_irfs.pdf` — Results §1 (causal feasibility, state dynamics, R&D, curvature, heterogeneity)
- `figures/fig2_theory_and_pooled_laffer.pdf` — Results §2 (memory witness, pooled Laffer curves, horizon & spending phase shift)
- `figures/fig3_identification_and_ablation.pdf` — Results §3 (13-model identification comparison, IRF PPC, memory overhang, OOS validation)
- `figures/fig4_country_laffer_atlas.pdf` — Results §4 (16-country atlas, posterior probability heatmap, endogenous debt paths)
- `figures/fig5_tax_and_spending_composition.pdf` — Results §5 (direct vs indirect, CIT pass-through, spending multipliers, 2023 tax mix)
- `figures/figS1_pretrends_and_robustness.pdf` — SI (pre-trends, LP robustness, U.S. cut-vs-hike asymmetry, beta sensitivity)
- `figures/figS2_country_curves_grid.pdf` — SI (30-year Laffer curves for 8 major economies)
