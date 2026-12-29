"""Refit short-horizon structural responses, test h=6..10, stress-test h=30.

Run with python scripts/targeted_validation.py. Only the supplied data and
results are read. See docs/targeted_validation.md for methods and limitations.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.stats import f, t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from laffer_curve.foundational_audits import AUG_CTRLS, _simulate_factor_irf_np
from laffer_curve.imf_global_validation import parse_adler2024_workbook
from laffer_curve.jpube_phase4 import _fit_memory_kernel_gls
from laffer_curve.local_projections import compute_joint_irf_covariance, prepare_lp_controls

RESULTS = ROOT / "results"
OUT = RESULTS / "targeted" / "validation"
SAMPLES = {"AFG": "afg_full_1978_2014", "IMF": "adler_exact_oecd16"}
TRAIN = list(range(6))
TEST = list(range(6, 11))
FACTORS = [("tax_total", 1., "tax"), ("log_k_pc", 100., "K"),
           ("log_tfp", 100., "A"), ("log_hc", 100., "H"), ("log_l_pc", 100., "L")]
GDP = [("log_y_pc", 100., "GDP")]
SCALES = np.array([.4, 1., .2, 1.])
MODELS = ["memory", "no_memory", "memory_stage1", "no_memory_stage1"]
SEED = 142  # paper's primary seed 42 + 100


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def samples():
    core = prepare_lp_controls(pd.read_csv(ROOT / "data/processed/causal_panel_16.csv"))
    raw = parse_adler2024_workbook(ROOT / "data/raw/adler2024_wp24210.xlsx")
    shocks = ["adler_tax", "adler_spend"]
    imf = core.merge(raw.loc[raw.group == "OECD17", ["iso3", "year", *shocks]],
                     how="left", on=["iso3", "year"], validate="1:1").sort_values(["iso3", "year"])
    imf[shocks] = imf[shocks].fillna(0.).where(imf.year.between(1978, 2020), np.nan)
    imf = prepare_lp_controls(imf)
    for col in shocks:
        imf[col + "_l1"] = imf.groupby("iso3")[col].shift(1)
    controls = ["d_log_y_pc_l1", "d_log_y_pc_l2", "d_log_y_pc_l3", "d_tax_total_l1",
                "d_tax_total_l2", "debt_gdp_l1", "d_debt_gdp_l1", "adler_tax_l1", "adler_spend_l1"]
    return {"AFG": (core, ["afg_tax_total_imp", "afg_spend_total_imp"], AUG_CTRLS, 2014),
            "IMF": (imf, shocks, controls, 2019)}


def weights(df):
    a = df[df.year.between(1972, 2019)].groupby("iso3").alpha_k.mean().mean()
    return np.array([a, 1., 1.-a, 1.-a])


def beta_resid(u, a, b):
    """Signed square root of twice the Beta log-density drop from its mode."""
    m = (a - 1) / (a + b - 2)
    dev = (a-1)*np.log(m/u) + (b-1)*np.log((1-m)/(1-u))
    return np.sign(u-m) * np.sqrt(np.maximum(0., 2*dev))


def fit_structural(target, cov, w, *, memory, stage=None):
    """Pooled MAP restricted to the tax and four-factor block on h=0..5.

    No interaction, country-relative or investment moments enter. No h>=6 LP
    estimate or covariance enters the calibration or pass-through forecast.
    """
    target = np.asarray(target)
    cov = np.asarray(cov)
    if target.shape != (30,) or cov.shape != (30, 30):
        raise ValueError("Expected six training horizons for each of five outcomes")
    whitener = np.linalg.inv(np.linalg.cholesky(cov + np.eye(30)*np.diag(cov).mean()*1e-8))
    pa = np.array([4., 2., 5., 2.5])
    pb = np.array([1.5, 3., 1.5, 2.5])
    # Standardize theta coordinates. Optimize bounded Beta variates in level space.
    n = 14 + 4*int(memory)
    prior = np.r_[np.full(4, 2/3) if memory else [],
                  np.r_[(pa-1)/(pa+pb-2), np.full(4, .5/14.5)] if stage is None else []]
    bounds = (np.r_[np.full(n, -np.inf), np.full(len(prior), 1e-6)],
              np.r_[np.full(n, np.inf), np.full(len(prior), 1-1e-6)])

    def unpack(z):
        p = z[:, :6]
        imp = z[:, 6:10]*SCALES
        lvl = z[:, 10:14]*.06*SCALES
        mem = z[:, 14:18]*1.8*SCALES if memory else np.zeros_like(imp)
        rho = .1 + .8*z[:, n:n+4] if memory else np.zeros_like(imp)
        if stage is None:
            phi = -.30 + 1.24*z[:, -8:-4]
            lam = .12*z[:, -4:]
        else:
            phi, lam = (np.broadcast_to(a, imp.shape) for a in stage)
        return p, (phi, lam, rho, imp, mem, lvl)

    def residuals(z):
        p, args = unpack(z)
        factors = _simulate_factor_irf_np(*args, np.diff(p, axis=1, prepend=0.))
        fitted = np.column_stack([p, factors.transpose(0, 2, 1).reshape(len(z), -1)])
        r = [(fitted-target) @ whitener.T, p/1.5, z[:, 6:n]]
        if memory:
            r.append(beta_resid(z[:, n:n+4], 3., 2.))
        if stage is None:
            r.extend([beta_resid(z[:, -8:-4], pa, pb), beta_resid(z[:, -4:], 1.5, 15.)])
        return np.column_stack(r)

    def jac(z):
        h = 1e-5*np.maximum(1., np.abs(z))
        h = np.minimum(h, .4*np.minimum(z-bounds[0], bounds[1]-z))
        delta = np.diag(h)
        a, b = np.split(residuals(np.vstack([z+delta, z-delta])), 2)
        return ((a-b)/(2*h[:, None])).T

    def solve(path):
        start = np.r_[path, np.zeros(n-6), prior]
        return least_squares(lambda z: residuals(z[None, :])[0], start, jac=jac, bounds=bounds,
                             ftol=1e-10, xtol=1e-10, gtol=1e-9, max_nfev=500)

    # Both signs permitted. Check a second starting path to avoid local modes.
    solutions = [solve(target[:6]), solve(-target[:6])]
    best = min(solutions, key=lambda s: s.cost)
    if not best.success or not np.isfinite(best.cost):
        raise RuntimeError(best.message)
    p, args = unpack(best.x[None, :])
    path = np.pad(p[0], (0, 5), mode="edge")
    loss = -_simulate_factor_irf_np(*args, np.diff(path, prepend=0.))[0] @ w
    unit = -_simulate_factor_irf_np(*args, np.r_[1., np.zeros(30)])[0] @ w
    np.testing.assert_allclose(np.convolve(unit, np.diff(path, prepend=0.))[:11], loss, atol=1e-9)
    names = ["phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem", "theta_lvl"]
    return dict(pred=loss[6:], unit=unit, pass_through=p[0], train_loss=loss[:6],
                params={k: v[0] for k, v in zip(names, args)},
                objective=best.cost, optimality=best.optimality, evaluations=best.nfev)


def benchmarks(y, se):
    if len(y) != 6 or len(se) != 6:
        raise ValueError("Expected six GDP training moments")
    slope = max(.5*(y[5]-y[3]), .05*abs(y[5]))
    fade = y[5]*2.**(-np.arange(1., 6.)/5.)
    upper = np.maximum(fade, y[5] + slope*np.cumsum(.82**np.arange(5)))
    return {"S17_scalar": _fit_memory_kernel_gls(np.arange(6.), y, se)[6:],
            "flat_h5": np.full(5, y[5]), "flat_h3_5": np.full(5, y[3:].mean()),
            "decay_5y": fade, "S17_upper": upper}


def evaluate(sample, stage, omit=None):
    panel, shocks, controls, end = sample
    if omit is not None:
        panel = panel[panel.iso3 != omit]
    w = weights(panel)

    def lp(specs, horizons):
        return compute_joint_irf_covariance(
            panel, specs, shocks, shocks[0], horizons=horizons, control_cols=controls,
            shock_year_min=1978, shock_year_max=end, outcome_year_max=2019)

    # Fit with training-only covariance shrinkage. GDP forecasts from the
    # structural equations do not condition on target GDP LP responses.
    train = lp(FACTORS, TRAIN)
    fits = {name: fit_structural(train["beta"], train["cov_matrix"], w,
                                 memory=name.startswith("memory"),
                                 stage=stage if name.endswith("stage1") else None)
            for name in MODELS}
    short = lp(GDP, TRAIN)
    pred = benchmarks(-np.array(short["beta"]), np.array(short["se_cons"]))
    pred.update({k: v["pred"] for k, v in fits.items()})
    held = lp(GDP, TEST)
    y = -np.array(held["beta"])
    return dict(y=y, se=np.array(held["se_cons"]), pred=pred, fits=fits, alpha=w[0],
                train_lp=np.asarray(train["beta"]).reshape(5, 6),
                train_gdp=-np.array(short["beta"]), train_gdp_se=np.array(short["se_cons"]))


def check_s17(results):
    old = read("jpube_phase4_partial_id.json")["analysis_5c_extrapolation_validation"]
    for sample, base in results.items():
        split = old["out_of_horizon_validation"][SAMPLES[sample]]["splits"]["train_h0_5_eval_h6_10"]
        for key, arr in [("obs_loss_pct", base["y"]), ("obs_se", base["se"]),
                         ("pred_memory", base["pred"]["S17_scalar"]),
                         ("box_hi", base["pred"]["S17_upper"])]:
            np.testing.assert_allclose(arr, [v[key] for v in split["eval_detail"]], atol=.00051)


def to_json(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    raise TypeError(type(obj))


def refit():
    panels = samples()
    summary = read("model_summaries.json")["obs_only_memory"]["param_summary"]
    stage = [summary[k]["mean"] for k in ("phi_ar", "lam_conv")]
    countries = sorted(panels["AFG"][0].iso3.unique())
    if len(countries) != 16 or countries != sorted(panels["IMF"][0].iso3.unique()):
        raise ValueError("Expected matched country panels")
    runs = {}
    for omit in [None] + countries:
        label = omit or "full"
        print(f"Re-estimating both panels, {label=}", flush=True)
        runs[label] = {s: evaluate(panels[s], stage, omit) for s in SAMPLES}
        if omit is None:
            check_s17(runs[label])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "refits.json").write_text(json.dumps(runs, default=to_json, indent=2, allow_nan=False)
                                     + "\n", encoding="utf-8")
    return runs


def jackknife(rows):
    """Rows are full panel followed by matched country deletions."""
    loo = np.asarray(rows[1:])
    g = len(loo)
    dev = (loo - loo.mean(axis=0))*np.sqrt((g-1.)/g)
    return dev.T @ dev


@lru_cache(maxsize=1)
def signs(g):
    # Enumerate the same sign for each country's entire score vector.
    return 2.*((np.arange(2**g)[:, None] >> np.arange(g)) & 1)-1.


def test_errors(errors):
    """Signed equal-weight test and joint zero-vector test with estimated covariance."""
    g, q = len(errors)-1, errors.shape[1]
    err = errors[0]
    V = jackknife(errors)
    se = np.sqrt(V.mean())
    d = np.sqrt(np.diag(V))
    corr = V / np.outer(d, d)
    if np.linalg.matrix_rank(V) != q or q >= g:
        raise ValueError("Insufficient degrees of freedom for Wald test")
    wald = err @ np.linalg.solve(V, err)
    # Approximate Hotelling reference under a cluster linearization.
    fstat = wald*(g-q)/(q*(g-1))
    half = t.ppf(.975, g-1)*se
    # A two-sided check for average bias and a one-sided, simultaneous
    # upper-tail check for positive errors, particularly for S17's ceiling.
    influence = (errors[1:] - errors[1:].mean(axis=0))*np.sqrt((g-1.)/g)
    null = signs(g) @ influence
    p_sign = np.mean(abs(null.mean(axis=1)) >= abs(err.mean()))
    p_max = np.mean(np.max(null/d, axis=1) >= np.max(err/d))
    return dict(n_horizons=q, n_positive=int((err > 0).sum()), mean_error=err.mean(),
                mean_se=se, mean_lo95=err.mean()-half, mean_hi95=err.mean()+half,
                p_mean=2*t.sf(abs(err.mean()/se), g-1), p_mean_sign=p_sign, p_positive_max=p_max,
                wald=wald, f_stat=fstat, f_df1=q, f_df2=g-q, p_joint=f.sf(fstat, q, g-q),
                mean_corr=corr[np.triu_indices(q, 1)].mean(), condition_number=np.linalg.cond(V),
                rmse=np.sqrt(np.mean(err**2)), mae=np.mean(abs(err)))


def bias_shift(errors, exposure):
    """Constant extra step response from h6 implies error d*p[h-6] at h=6..10."""
    den = np.sum(exposure**2, axis=1)
    if den.min() < 1e-8:
        raise ValueError("No early first-stage signal for the scenario")
    delta = np.sum(errors*exposure, axis=1)/den
    se = np.sqrt(jackknife(delta))
    half = t.ppf(.975, len(delta)-2)*se
    return dict(delta=delta[0], delta_se=se, delta_lo95=delta[0]-half, delta_hi95=delta[0]+half,
                sum_sq_exposure=den[0], min_loo_sum_sq_exposure=den[1:].min(),
                residual_rmse=np.mean((errors[0]-delta[0]*exposure[0])**2)**.5)


def alternative_forecasts(runs):
    """Separate h5 level-fit error from extrapolation and vary future tax paths."""
    for pair in runs.values():
        for a in pair.values():
            fit = a["fits"]["memory"]
            p = fit["pass_through"]
            a["pred"]["memory_anchor"] = (np.asarray(fit["pred"]) + a["train_gdp"][5]
                                           - fit["train_loss"][5])
            future = np.r_[p, np.full(5, np.mean(p[3:]))]
            a["pred"]["memory_tax_h3_5"] = np.convolve(fit["unit"], np.diff(future, prepend=0.))[6:11]


def summarize(runs):
    alternative_forecasts(runs)
    checks, details, shifts, cov_rows, comparisons = [], [], [], [], []
    groups = [("AFG", ["AFG"]), ("IMF", ["IMF"]), ("paired", list(SAMPLES))]
    for name, panels in groups:
        def stack(fun):
            return np.stack([np.concatenate([fun(run[s]) for s in panels]) for run in runs.values()])

        observed = stack(lambda a: a["y"])
        labels = [s + "_h" + str(h) for s in panels for h in TEST]
        all_errors = {}
        for model in runs["full"]["AFG"]["pred"]:
            key = dict(panel=name, model=model)
            pred = stack(lambda a: a["pred"][model])
            errors = observed-pred
            all_errors[model] = errors
            checks.append(dict(**key, **test_errors(errors)))
            V = jackknife(errors)
            for i, lab in enumerate(labels):
                for j, lab2 in enumerate(labels):
                    cov_rows.append(dict(**key, row=lab, col=lab2, covariance=V[i, j]))
                if name != "paired":
                    details.append(dict(**key, h=TEST[i], observed=observed[0, i],
                                        obs_lp_se=runs["full"][name]["se"][i],
                                        forecast=pred[0, i], error=errors[0, i],
                                        error_jk_se=V[i, i]**.5))
            if model in MODELS or model == "memory_anchor":
                fit_name = model if model in MODELS else "memory"
                exposure = stack(lambda a: a["fits"][fit_name]["pass_through"][:5])
                shifts.append(dict(**key, **bias_shift(errors, exposure)))
        for model in MODELS:
            for alt in ["flat_h5", "flat_h3_5", "decay_5y", "S17_scalar"]:
                diff = np.mean(all_errors[model]**2-all_errors[alt]**2, axis=1)
                se = np.sqrt(jackknife(diff))
                half = t.ppf(.975, len(diff)-2)*se
                comparisons.append(dict(panel=name, model=model, benchmark=alt, mse_gap=diff[0],
                                        se=se, lo95=diff[0]-half, hi95=diff[0]+half))
    for fname, rows in [("tests", checks), ("predictions", details), ("error_covariance", cov_rows),
                        ("bias_shifts", shifts), ("comparisons", comparisons)]:
        pd.DataFrame(rows).to_csv(OUT / f"{fname}.csv", index=False, float_format="%.12g")
    return shifts


def paper_kernel(alpha):
    """Full-calibration posterior used only for the subsequent counterfactual exercise."""
    with np.load(RESULTS / "primary_posterior_draws.npz") as data:
        ids = np.random.default_rng(SEED).choice(len(data["gamma"]), size=2000, replace=False)
        args = [data[k][ids] for k in ["phi_ar", "lam_conv", "rho", "theta_imp", "theta_mem", "theta_lvl"]]
        unit = -_simulate_factor_irf_np(*args, np.r_[1., np.zeros(30)])
        return unit @ np.array([alpha, 1., 1.-alpha, 1.-alpha]), data["gamma"][ids]


def fiscal(kernels, gamma):
    """Primary debt/transfer surface on the paper's grid. Rates are fractions."""
    grid = np.linspace(.05, .80, 151)
    tau0 = .36
    dp = (grid-tau0 + .5*gamma[:, None]*(grid**2-tau0**2))/(1 + tau0*gamma[:, None])
    i = np.argmin(abs(grid-tau0))
    pv = np.zeros_like(dp)
    for h, k in enumerate(kernels.T):
        pv += (.96*np.exp(.015))**h * np.exp(np.clip(-dp*k[:, None], -3.5, 3.5))
    rev = grid*pv
    stars = grid[np.argmax(rev, axis=1)]
    sfr = (rev[:, i+1]-rev[:, i-1])/(grid[i+1]-grid[i-1])/pv[:, i]
    return dict(tau_star_median=np.median(stars), tau_star_q05=np.quantile(stars, .05),
                tau_star_q95=np.quantile(stars, .95), frac_at_upper_bound=np.mean(stars == .8),
                prob_obs_above_star=np.mean(tau0 > stars), sfr_at_tau0_median=np.median(sfr),
                prob_positive_sfr=np.mean(sfr > 0), sfr_at_tau0_q05=np.quantile(sfr, .05),
                sfr_at_tau0_q95=np.quantile(sfr, .95))


def scenarios(runs, shifts):
    base = runs["full"]
    k, gamma = paper_kernel(base["AFG"]["alpha"])
    stats = fiscal(k, gamma)
    archived = read("primary_laffer_surfaces.json")["pooled_policies"]["transfers_or_debt"]["horizons"]["30"]
    for col in stats.keys() & archived.keys():
        np.testing.assert_allclose(stats[col], archived[col], rtol=1e-8, atol=1e-9)
    rows = [dict(panel="AFG", calibration="full_posterior", model="memory", scenario="none",
                 first_h=11, shift=0., **stats)]
    for rec in shifts:
        sample, model = rec["panel"], rec["model"]
        if model not in ("memory", "memory_anchor"):
            continue
        # No change to already calibrated h=0..10 on the paper's posterior.
        # Start the correction at h=6 on the short-horizon MAP projections.
        for cal in ["full_posterior", "short_fit"]:
            if cal == "short_fit":
                if sample == "paired" or model == "memory_anchor":
                    continue
                kernels = np.asarray(base[sample]["fits"][model]["unit"])[None, :]
                gam = np.array([0.])  # linear distortion for training-only scenarios
                start = 6
            else:
                kernels, gam, start = k, gamma, 11
            for scenario, value in [("none", 0.), ("persistent", rec["delta"]),
                                    ("half", rec["delta"]/2), ("fade_5y", rec["delta"]),
                                    ("lo95", rec["delta_lo95"]), ("hi95", rec["delta_hi95"])]:
                if cal == "full_posterior" and scenario == "none":
                    continue
                if model == "memory_anchor" and scenario != "persistent":
                    continue
                adjust = np.zeros(31)
                adjust[start:] = value
                if scenario == "fade_5y":
                    adjust[11:] *= .5**(np.arange(1., 21.)/5.)
                rows.append(dict(panel=sample, calibration=cal, model=model, scenario=scenario,
                                 first_h=start, shift=value, **fiscal(kernels+adjust, gam)))
    pd.DataFrame(rows).to_csv(OUT / "scenarios_30y.csv", index=False, float_format="%.12g")


def main():
    runs = refit()
    shifts = summarize(runs)
    scenarios(runs, shifts)
    print(f"Validation completed. Outputs in {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
