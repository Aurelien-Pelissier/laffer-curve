"""Priority 3 & Priority 5 Final JPubE Analysis:
  - Priority 3: Statistically Valid Inference for Partial Identification (Joint Confidence-Region
    Projection + Certified McCormick Outer LP + Wild-Cluster Bootstrap Projection + Comprehensive
    Monte Carlo Coverage & Weak-ID Benchmark + Kernel Shape / Calibration / Linear vs Nonlinear SFR).
  - Priority 5: Rigorous Common-Continuation Sharpness Audit (evaluating exact shared rule
    K^{(b)}(t; a) = K_lo^{(b)}(t) + a_t [K_hi^{(b)}(t) - K_lo^{(b)}(t)] across all 5 core models
    & 16 countries, testing pure endpoints a=0 / a=1 as direct sharpness witnesses plus global
    optimization over common a in [0,1]^20, sensitivity across half-life, slope cap, persistence
    and smoothness restrictions, AND Priority 6 single-peakedness verification of R_T(tau)).
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import linprog, minimize

from .econometric_audits import WEBB_WEIGHTS
from .foundational_audits import AUG_CTRLS, _dphi_tilde_quad, _phi_tilde_quad, _simulate_factor_irf_np
from .jpube_phase4 import _solve_lp_bounds_single, _toeplitz_lower
from .local_projections import _demean_twoway, compute_joint_irf_covariance, prepare_lp_controls
from .theory import exact_dinkelbach_continuation_bounds


# ---------------------------------------------------------------------------
# Priority 3A: Joint Confidence-Region Projection (Exact Inner + Certified McCormick Outer LP!)
# ---------------------------------------------------------------------------

def _direct_bound_vec(H1: int, class_name: str, eps: float, rho_decay: float = 0.70) -> np.ndarray:
    if class_name == "short_lived_decaying":
        return eps * (rho_decay ** np.arange(H1, dtype=float))
    return np.full(H1, float(eps), dtype=float)


def compute_recursive_unrestricted_k_bounds(
    tau_lo: np.ndarray,
    tau_hi: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    b_z: np.ndarray,
    w_obj: np.ndarray | None = None,
) -> dict[str, Any]:
    """Derive exact finite recursive coordinate bounds for unrestricted k in R^{H+1}
    whenever 0 is excluded from the impact pass-through interval [tau_lo[0], tau_hi[0]]:
        a = min{ |theta^tau_0| : theta^tau_0 in [tau_lo[0], tau_hi[0]] } > 0.
    Computes BOTH:
      (1) Closed-form symmetric norm recursion (Corollary 2 Theorem bound):
            |k_0| <= M_0 / a,   |k_h| <= (M_h + sum_{j=0}^{h-1} L_{h-j} |k_j|) / a,
          where M_h = max(|y_lo_h|, |y_hi_h|) + b_h and L_m = max(|tau_lo_m|, |tau_hi_m|).
      (2) Tighter exact signed interval-arithmetic recursion [k_lo_h, k_hi_h] subseteq [-B_h, B_h]
          that holds for EVERY feasible (theta^tau, theta^y, k, zeta) in C_{1-alpha} x R^{H+1} x Z(eps).
    """
    H1 = len(tau_lo)
    zero_in_impact = bool(tau_lo[0] <= 0.0 <= tau_hi[0])
    if zero_in_impact:
        return {
            "finite": False,
            "zero_in_impact": True,
            "a_min_abs_tau0": 0.0,
            "symmetric_B": None,
            "interval_bounds": None,
            "Kbar_interval_bound": None,
            "Kbar_symmetric_bound": None,
        }

    a = float(min(abs(tau_lo[0]), abs(tau_hi[0])))
    M = np.maximum(np.abs(y_lo), np.abs(y_hi)) + b_z
    L = np.maximum(np.abs(tau_lo), np.abs(tau_hi))
    B = np.zeros(H1, dtype=float)
    for h in range(H1):
        rhs = float(M[h])
        for j in range(h):
            rhs += float(L[h - j]) * B[j]
        B[h] = rhs / a

    # Tighter exact signed interval arithmetic for theta^tau_0 * k_h = (-theta^y_h - zeta_h) - sum_{j<h} theta^tau_{h-j} k_j
    k_lo = np.zeros(H1, dtype=float)
    k_hi = np.zeros(H1, dtype=float)
    t0L, t0U = float(tau_lo[0]), float(tau_hi[0])
    for h in range(H1):
        rL = float(-y_hi[h] - b_z[h])
        rU = float(-y_lo[h] + b_z[h])
        for j in range(h):
            m = h - j
            tL, tU = float(tau_lo[m]), float(tau_hi[m])
            prods = (tL * k_lo[j], tL * k_hi[j], tU * k_lo[j], tU * k_hi[j])
            rL -= max(prods)
            rU -= min(prods)
        quots = (rL / t0L, rL / t0U, rU / t0L, rU / t0U)
        k_lo[h] = min(quots)
        k_hi[h] = max(quots)

    kbar_int = None
    kbar_sym = None
    if w_obj is not None:
        L_mat = np.tril(np.ones((H1, H1), dtype=float))
        c_k = L_mat.T @ w_obj
        lo_iv = float(sum(min(c_k[j] * k_lo[j], c_k[j] * k_hi[j]) for j in range(H1)))
        hi_iv = float(sum(max(c_k[j] * k_lo[j], c_k[j] * k_hi[j]) for j in range(H1)))
        sym_rad = float(np.sum(np.abs(c_k) * B))
        kbar_int = [round(lo_iv, 3), round(hi_iv, 3)]
        kbar_sym = [round(-sym_rad, 3), round(sym_rad, 3)]

    return {
        "finite": True,
        "zero_in_impact": False,
        "a_min_abs_tau0": round(a, 4),
        "symmetric_B": [float(x) for x in B],
        "interval_bounds": [(float(k_lo[h]), float(k_hi[h])) for h in range(H1)],
        "Kbar_interval_bound": kbar_int,
        "Kbar_symmetric_bound": kbar_sym,
    }


def _build_mccormick_lp_system(
    tau_lo: np.ndarray,
    tau_hi: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    b_z: np.ndarray,
    k_bounds_vec: list[tuple[float, float]],
    *,
    nonneg_K: bool = True,
    monotone_K: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[tuple[float | None, float | None]], int]:
    """Assemble (A_ub, b_ub, bounds, n_var) for the exact McCormick outer LP relaxation."""
    H1 = len(tau_lo)
    z_pairs = [(h, j) for h in range(H1) for j in range(h + 1)]
    n_z = len(z_pairs)
    z_idx = {pair: 2 * H1 + idx for idx, pair in enumerate(z_pairs)}
    n_var = 2 * H1 + n_z

    bounds: list[tuple[float | None, float | None]] = (
        [(float(k_bounds_vec[j][0]), float(k_bounds_vec[j][1])) for j in range(H1)]
        + [(float(tau_lo[m]), float(tau_hi[m])) for m in range(H1)]
        + [(None, None)] * n_z
    )

    n_rows = 4 * n_z + 2 * H1 + (H1 if nonneg_K else 0) + (H1 if monotone_K else 0)
    A_ub = np.zeros((n_rows, n_var), dtype=float)
    b_ub = np.zeros(n_rows, dtype=float)
    row = 0

    # 1. Exact McCormick linear envelopes for z_{h,j} = theta^tau_{h-j} * k_j
    for (h, j) in z_pairs:
        m = h - j
        tL, tU = float(tau_lo[m]), float(tau_hi[m])
        kL, kU = float(k_bounds_vec[j][0]), float(k_bounds_vec[j][1])
        zi = z_idx[(h, j)]
        ti = H1 + m
        # (1) -z + tL*k + kL*t <= tL*kL
        A_ub[row, zi] = -1.0; A_ub[row, j] = tL; A_ub[row, ti] = kL; b_ub[row] = tL * kL; row += 1
        # (2) -z + tU*k + kU*t <= tU*kU
        A_ub[row, zi] = -1.0; A_ub[row, j] = tU; A_ub[row, ti] = kU; b_ub[row] = tU * kU; row += 1
        # (3)  z - tU*k - kL*t <= -tU*kL
        A_ub[row, zi] = 1.0; A_ub[row, j] = -tU; A_ub[row, ti] = -kL; b_ub[row] = -tU * kL; row += 1
        # (4)  z - tL*k - kU*t <= -tL*kU
        A_ub[row, zi] = 1.0; A_ub[row, j] = -tL; A_ub[row, ti] = -kU; b_ub[row] = -tL * kU; row += 1

    # 2. Mediation + direct-effect + output-confidence-box constraints
    for h in range(H1):
        for j in range(h + 1):
            zi = z_idx[(h, j)]
            A_ub[row, zi] = 1.0
            A_ub[row + 1, zi] = -1.0
        b_ub[row] = float(-y_lo[h] + b_z[h])
        b_ub[row + 1] = float(y_hi[h] + b_z[h])
        row += 2

    # 3. Kernel shape restrictions K_reg
    if nonneg_K:
        for h in range(H1):
            A_ub[row, : h + 1] = -1.0
            b_ub[row] = 0.0
            row += 1
    if monotone_K:
        for h in range(H1):
            A_ub[row, h] = -1.0
            b_ub[row] = 0.0
            row += 1

    return A_ub, b_ub, bounds, n_var


def solve_certified_mccormick_outer_lp(
    tau_lo: np.ndarray,
    tau_hi: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    w_obj: np.ndarray,
    *,
    class_name: str = "persistent_box",
    eps: float = 0.50,
    rho_decay: float = 0.70,
    k_box: tuple[float, float] = (-3.0, 6.0),
    k_bounds_vec: list[tuple[float, float]] | None = None,
    nonneg_K: bool = True,
    monotone_K: bool = False,
) -> dict[str, Any]:
    """Provably valid CERTIFIED OUTER LINEAR-PROGRAMMING RELAXATION of the nonconvex joint
    confidence-region projection:
        I_{1-alpha}(eps) = { w' S k : (theta^tau, theta^y) in B_tau x B_y,
                                      T_tau k + zeta = -theta^y,
                                      zeta in Z(eps),  S k in K_reg }.

    Proof of validity:
      For every entry m = h - j in {0..H} and every variable k_j in [k_L_j, k_U_j] with
      theta^tau_m in [t_L_m, t_U_m], introduce auxiliary variable z_{h,j} = theta^tau_{h-j} * k_j.
      By McCormick (1976) convex envelopes, ANY feasible (theta^tau, k) satisfies the four
      exact linear inequalities. Therefore EVERY feasible tuple (theta^tau, theta^y, k, zeta)
      in the true nonconvex projection I_{1-alpha}(eps) is strictly feasible for this LP,
      guaranteeing [Kbar_outer_min, Kbar_outer_max] SUPSETEQ I_{1-alpha}(eps)!
    """
    H1 = len(tau_lo)
    zero_in_impact = bool(tau_lo[0] <= 0.0 <= tau_hi[0])
    kb_vec = [(float(k_box[0]), float(k_box[1]))] * H1 if k_bounds_vec is None else [(float(a), float(b)) for a, b in k_bounds_vec]
    L_mat = np.tril(np.ones((H1, H1), dtype=float))
    c_k = L_mat.T @ w_obj
    b_z = _direct_bound_vec(H1, class_name, eps, rho_decay)

    A_ub, b_ub, bounds, n_var = _build_mccormick_lp_system(
        tau_lo, tau_hi, y_lo, y_hi, b_z, kb_vec, nonneg_K=nonneg_K, monotone_K=monotone_K,
    )
    c_full = np.zeros(n_var, dtype=float)
    c_full[:H1] = c_k

    r_min = linprog(c_full, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    r_max = linprog(-c_full, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if (not r_min.success) or (not r_max.success):
        return {
            "feasible": False,
            "zero_in_impact_box": zero_in_impact,
            "Kbar_outer_bounds": None,
        }
    return {
        "feasible": True,
        "zero_in_impact_box": zero_in_impact,
        "Kbar_outer_bounds": [round(float(r_min.fun), 3), round(float(-r_max.fun), 3)],
    }


def solve_tightened_mccormick_outer_lp(
    tau_lo: np.ndarray,
    tau_hi: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    w_obj: np.ndarray,
    *,
    class_name: str = "persistent_box",
    eps: float = 0.50,
    rho_decay: float = 0.70,
    k_box: tuple[float, float] = (-3.0, 6.0),
    k_bounds_vec: list[tuple[float, float]] | None = None,
    nonneg_K: bool = True,
    monotone_K: bool = False,
    n_sub_tau0: int = 8,
    n_sub_tau1: int = 2,
    obbt_passes: int = 2,
) -> dict[str, Any]:
    """Provably valid TIGHTENED CERTIFIED OUTER PROJECTION via piecewise domain subdivision
    on (theta^tau_0, theta^tau_1) combined with Optimization-Based Bound Tightening (OBBT) on k_0..k_H.

    Mathematical certification:
      1. Partitioning [tau_lo[0], tau_hi[0]] x [tau_lo[1], tau_hi[1]] into M disjoint cells whose
         union equals C_{1-alpha} preserves exact outer containment when taking the union
         [min_m lo_m, max_m hi_m] over all feasible cells.
      2. Within each cell m, both forward interval propagation (when 0 not in [tau_lo_m[0], tau_hi_m[0]])
         and LP-based OBBT (minimizing/maximizing each k_j over a valid McCormick relaxation of cell m,
         with a 1e-7 numerical safety margin) strictly preserve every feasible point of cell m while
         shrinking the bilinear McCormick envelope gap O((tU - tL)(kU - kL)).
      3. Guarantees: supt_inner <= exact_projection <= supt_outer_tight <= supt_outer_std.
    """
    H1 = len(tau_lo)
    zero_in_impact = bool(tau_lo[0] <= 0.0 <= tau_hi[0])
    base_kb = [(float(k_box[0]), float(k_box[1]))] * H1 if k_bounds_vec is None else [(float(a), float(b)) for a, b in k_bounds_vec]
    L_mat = np.tril(np.ones((H1, H1), dtype=float))
    c_k = L_mat.T @ w_obj
    b_z = _direct_bound_vec(H1, class_name, eps, rho_decay)

    edges0 = np.linspace(float(tau_lo[0]), float(tau_hi[0]), max(int(n_sub_tau0), 1) + 1)
    edges1 = np.linspace(float(tau_lo[1]), float(tau_hi[1]), max(int(n_sub_tau1), 1) + 1) if H1 > 1 else np.array([0.0, 0.0])

    lo_global = float("inf")
    hi_global = float("-inf")
    n_cells_total = 0
    n_cells_feasible = 0

    for i0 in range(len(edges0) - 1):
        for i1 in range(max(len(edges1) - 1, 1)):
            n_cells_total += 1
            tlo_c = tau_lo.copy(); thi_c = tau_hi.copy()
            tlo_c[0], thi_c[0] = float(edges0[i0]), float(edges0[i0 + 1])
            if H1 > 1 and n_sub_tau1 > 1:
                tlo_c[1], thi_c[1] = float(edges1[i1]), float(edges1[i1 + 1])

            cur_kb = list(base_kb)
            if monotone_K:
                cur_kb = [(max(a, 0.0), b) for a, b in cur_kb]
            elif nonneg_K:
                cur_kb[0] = (max(cur_kb[0][0], 0.0), cur_kb[0][1])

            # Instant valid analytic bound propagation on cell m whenever 0 not in [tlo_c[0], thi_c[0]]
            if not (tlo_c[0] <= 0.0 <= thi_c[0]):
                rec_c = compute_recursive_unrestricted_k_bounds(tlo_c, thi_c, y_lo, y_hi, b_z)
                if rec_c["finite"]:
                    cell_empty = False
                    for j in range(H1):
                        iv_lo, iv_hi = rec_c["interval_bounds"][j]
                        nl = max(cur_kb[j][0], iv_lo - 1e-7)
                        nh = min(cur_kb[j][1], iv_hi + 1e-7)
                        if nl > nh + 1e-9:
                            cell_empty = True
                            break
                        cur_kb[j] = (nl, nh)
                    if cell_empty:
                        continue

            # OBBT passes: sequentially tighten each coordinate k_j using the valid outer McCormick LP
            cell_feasible = True
            for _ in range(max(int(obbt_passes), 0)):
                A_ub, b_ub, bnds, n_var = _build_mccormick_lp_system(
                    tlo_c, thi_c, y_lo, y_hi, b_z, cur_kb, nonneg_K=nonneg_K, monotone_K=monotone_K,
                )
                new_kb = list(cur_kb)
                for j in range(H1):
                    ej = np.zeros(n_var, dtype=float); ej[j] = 1.0
                    rj_min = linprog(ej, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
                    if not rj_min.success:
                        cell_feasible = False
                        break
                    rj_max = linprog(-ej, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
                    if not rj_max.success:
                        cell_feasible = False
                        break
                    nl = max(cur_kb[j][0], float(rj_min.fun) - 1e-7)
                    nh = min(cur_kb[j][1], float(-rj_max.fun) + 1e-7)
                    if nl > nh + 1e-8:
                        cell_feasible = False
                        break
                    new_kb[j] = (min(nl, nh), max(nl, nh))
                if not cell_feasible:
                    break
                cur_kb = new_kb

            if not cell_feasible:
                continue

            A_ub, b_ub, bnds, n_var = _build_mccormick_lp_system(
                tlo_c, thi_c, y_lo, y_hi, b_z, cur_kb, nonneg_K=nonneg_K, monotone_K=monotone_K,
            )
            c_full = np.zeros(n_var, dtype=float)
            c_full[:H1] = c_k
            r_min = linprog(c_full, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
            r_max = linprog(-c_full, A_ub=A_ub, b_ub=b_ub, bounds=bnds, method="highs")
            if r_min.success and r_max.success:
                n_cells_feasible += 1
                lo_global = min(lo_global, float(r_min.fun))
                hi_global = max(hi_global, float(-r_max.fun))

    if n_cells_feasible == 0:
        return {
            "feasible": False,
            "zero_in_impact_box": zero_in_impact,
            "n_cells_total": n_cells_total,
            "n_cells_feasible": 0,
            "Kbar_outer_bounds": None,
        }
    return {
        "feasible": True,
        "zero_in_impact_box": zero_in_impact,
        "n_cells_total": n_cells_total,
        "n_cells_feasible": n_cells_feasible,
        "Kbar_outer_bounds": [round(float(lo_global), 3), round(float(hi_global), 3)],
    }


def solve_inner_projection_sup_t(
    th_tau_hat: np.ndarray,
    th_y_hat: np.ndarray,
    tau_lo: np.ndarray,
    tau_hi: np.ndarray,
    y_lo: np.ndarray,
    y_hi: np.ndarray,
    w_obj: np.ndarray,
    *,
    class_name: str = "persistent_box",
    eps: float = 0.50,
    rho_decay: float = 0.70,
    k_box: tuple[float, float] | None = (-3.0, 6.0),
    nonneg_K: bool = True,
    monotone_K: bool = False,
    n_boundary_samples: int = 80,
    seed: int = 8200,
) -> dict[str, Any]:
    """Tight INNER approximation of the joint confidence-region projection over B_tau x B_y:
    Notice that for ANY fixed theta^tau in B_tau, optimizing jointly over (k, zeta, theta^y)
    with theta^y in [y_lo, y_hi] and |zeta_h| <= b_z[h] is an EXACT LINEAR PROGRAM with
    combined bound -y_hi - b_z <= T_tau k <= -y_lo + b_z!
    We evaluate this exact inner LP at key extreme/boundary points of B_tau (center, pure lower,
    pure upper, alternating corners, impact-extreme corners, and random boundary points of B_tau),
    yielding a guaranteed feasible INNER set contained inside the true projection I_{1-alpha}(eps),
    sandwiching the exact projection tightly against the certified McCormick outer LP!"""
    H1 = len(th_tau_hat)
    L_mat = np.tril(np.ones((H1, H1), dtype=float))
    c_vec = L_mat.T @ w_obj
    b_z = _direct_bound_vec(H1, class_name, eps, rho_decay)

    def _exact_lp_for_tau(tau_v: np.ndarray) -> tuple[float, float, bool]:
        T_mat = _toeplitz_lower(tau_v)
        A_list = [T_mat, -T_mat]
        b_list = [-y_lo + b_z, y_hi + b_z]
        if nonneg_K:
            A_list.append(-L_mat); b_list.append(np.zeros(H1))
        if monotone_K:
            A_list.append(-np.eye(H1)); b_list.append(np.zeros(H1))
        bnds = [k_box if k_box is not None else (None, None)] * H1
        r1 = linprog(c_vec, A_ub=np.vstack(A_list), b_ub=np.concatenate(b_list), bounds=bnds, method="highs")
        r2 = linprog(-c_vec, A_ub=np.vstack(A_list), b_ub=np.concatenate(b_list), bounds=bnds, method="highs")
        if r1.success and r2.success:
            return float(r1.fun), float(-r2.fun), True
        return float("nan"), float("nan"), False

    rng = np.random.default_rng(seed)
    cands = [
        th_tau_hat.copy(),
        tau_lo.copy(),
        tau_hi.copy(),
        np.where(np.arange(H1) % 2 == 0, tau_lo, tau_hi),
        np.where(np.arange(H1) % 2 == 0, tau_hi, tau_lo),
    ]
    # Impact-extreme corners (most influential for conditioning of T_tau!)
    for v0 in (tau_lo[0], tau_hi[0]):
        c1 = th_tau_hat.copy(); c1[0] = v0; cands.append(c1)
        c2 = tau_lo.copy(); c2[0] = v0; cands.append(c2)
        c3 = tau_hi.copy(); c3[0] = v0; cands.append(c3)
    for _ in range(n_boundary_samples):
        # Mix random vertices and interior points of B_tau
        u = rng.choice([0.0, 1.0], size=H1) if rng.random() < 0.6 else rng.uniform(0.0, 1.0, size=H1)
        cands.append(tau_lo + u * (tau_hi - tau_lo))

    lo_best, hi_best = float("inf"), float("-inf")
    n_ok = 0
    for tv in cands:
        if k_box is None and abs(tv[0]) < 0.03:
            continue
        lb, hb, ok = _exact_lp_for_tau(tv)
        if ok:
            n_ok += 1
            lo_best = min(lo_best, lb)
            hi_best = max(hi_best, hb)

    if n_ok == 0:
        return {"feasible": False, "Kbar_inner_bounds": None}
    return {
        "feasible": True,
        "n_feasible_tau_candidates": int(n_ok),
        "Kbar_inner_bounds": [round(float(lo_best), 3), round(float(hi_best), 3)],
    }


def _synchronized_wild_cluster_irf_draws(
    core16: pd.DataFrame,
    shock_cols: list[str],
    target_shock: str,
    ctrl_cols: list[str],
    *,
    n_boot: int = 399,
    seed: int = 8300,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate B synchronized country-level Webb (2023) wild-cluster bootstrap draws of the
    joint 22-vector (theta^tau_{0:10}, theta^y_{0:10}), preserving cross-outcome & cross-horizon dependence!"""
    df = core16.sort_values(["iso3", "year"]).copy()
    g = df.groupby("iso3", sort=False)
    # Precompute outcome differences and run OLS once per (outcome, h) to get cluster influence vectors
    countries = sorted(df["iso3"].unique().tolist())
    G = len(countries)
    c_to_i = {c: i for i, c in enumerate(countries)}
    H1 = 11

    b_tau = np.zeros(H1); b_y = np.zeros(H1)
    infl_tau = np.zeros((G, H1))
    infl_y = np.zeros((G, H1))

    for out_idx, (ocol, sc) in enumerate([("tax_total", 1.0), ("log_y_pc", 100.0)]):
        for h in range(H1):
            df["_dep"] = sc * (g[ocol].shift(-h) - g[ocol].shift(1))
            df["_brk_irl"] = g["irl_2015_level"].shift(-h) - g["irl_2015_level"].shift(1)
            df["_brk_deu"] = g["deu_1991_level"].shift(-h) - g["deu_1991_level"].shift(1)
            reg = list(shock_cols) + [c for c in ctrl_cols if c in df.columns] + ["_brk_irl", "_brk_deu"]
            reg = list(dict.fromkeys(reg))
            sub = df[df["year"].between(1978, 2014) & ((df["year"] + h) <= 2019)][["iso3", "year", "_dep"] + reg].dropna().copy()
            dm = _demean_twoway(sub, ["_dep"] + reg)
            y = dm["_dep"].to_numpy(float)
            X = dm[reg].to_numpy(float)
            ent = sub["iso3"].to_numpy()
            t_idx = reg.index(target_shock)
            XtX = np.linalg.pinv(X.T @ X, rcond=1e-10)
            beta = XtX @ (X.T @ y)
            resid = y - X @ beta
            # Cluster influence on target_shock coefficient: psi_g = e_t' (X'X)^{-1} X_g' resid_g
            dof_fac = np.sqrt((G / max(G - 1, 1)) * ((len(y) - 1) / max(len(y) - X.shape[1], 1)))
            v_proj = XtX[t_idx, :]  # (p,)
            for c_iso in np.unique(ent):
                m = ent == c_iso
                psi_g = dof_fac * float(v_proj @ (X[m].T @ resid[m]))
                if out_idx == 0:
                    infl_tau[c_to_i[c_iso], h] = psi_g
                else:
                    infl_y[c_to_i[c_iso], h] = psi_g
            if out_idx == 0:
                b_tau[h] = float(beta[t_idx])
            else:
                b_y[h] = float(beta[t_idx])

    rng = np.random.default_rng(seed)
    W = rng.choice(WEBB_WEIGHTS, size=(n_boot, G))
    tau_boot = b_tau[None, :] + W @ infl_tau  # (B, 11)
    y_boot = b_y[None, :] + W @ infl_y        # (B, 11)
    return b_tau, b_y, tau_boot, y_boot


def run_priority3_empirical_projection(core16: pd.DataFrame) -> dict[str, Any]:
    """Apply all three inference methods to the real AFG-16 data + document K_reg,
    infeasible draws, empirical calibration of eps, and fixed-weight linear vs nonlinear SFR."""
    print("[Priority 3A] Running empirical joint confidence-region projection, calibration & linear-vs-nonlinear SFR...")
    hs = list(range(0, 11))
    H1 = len(hs)
    disc = (0.96 * np.exp(0.015)) ** np.arange(H1, dtype=float)
    w_obj = disc / np.sum(disc)

    jc = compute_joint_irf_covariance(
        core16,
        [("tax_total", 1.0, "tax_gdp"), ("log_y_pc", 100.0, "gdp_pc")],
        ["afg_tax_total_imp", "afg_spend_total_imp"],
        "afg_tax_total_imp",
        horizons=hs,
        control_cols=AUG_CTRLS,
        shock_year_min=1978,
        shock_year_max=2014,
        outcome_year_max=2019,
    )
    b22 = np.asarray(jc["beta"], dtype=float)
    C22 = 0.5 * (np.asarray(jc["cov_matrix"], dtype=float) + np.asarray(jc["cov_matrix"], dtype=float).T)
    ev, evec = np.linalg.eigh(C22)
    C22_pd = (evec * np.maximum(ev, 1e-8)) @ evec.T
    se22 = np.sqrt(np.diag(C22_pd))
    th_tau_hat, th_y_hat = b22[:H1], b22[H1:]
    se_tau, se_y = se22[:H1], se22[H1:]

    # Calibrate simultaneous 90% sup-t critical value across all 22 responses (G=16 -> df=15)
    rng = np.random.default_rng(8400)
    L22 = np.linalg.cholesky(C22_pd)
    Z22 = rng.standard_normal((5000, 22)) @ L22.T
    chi_d = np.sqrt(rng.chisquare(15, size=5000) / 15.0)
    Tmax_22 = np.max(np.abs(Z22 / se22[None, :]) / chi_d[:, None], axis=1)
    q_supt_90 = float(np.quantile(Tmax_22, 0.90))
    # Also separate 11-dim sup-t & Bonferroni/pointwise for comparison
    q_pt_90 = float(stats.t.ppf(0.95, df=15))

    tau_lo_sup = th_tau_hat - q_supt_90 * se_tau
    tau_hi_sup = th_tau_hat + q_supt_90 * se_tau
    y_lo_sup = th_y_hat - q_supt_90 * se_y
    y_hi_sup = th_y_hat + q_supt_90 * se_y

    # Synchronized Webb wild-cluster bootstrap draws (B = 399)
    _, _, tau_boot, y_boot = _synchronized_wild_cluster_irf_draws(
        core16, ["afg_tax_total_imp", "afg_spend_total_imp"], "afg_tax_total_imp", AUG_CTRLS, n_boot=399, seed=8410,
    )
    # Gaussian draws (B = 500)
    dr_gauss = rng.multivariate_normal(b22, C22_pd, size=500)

    # Compare 3 inference methods across eps in {0.0, 0.25, 0.50} AND across K_reg specifications!
    k_reg_specs = {
        "bounded_nonneg_K": {"k_box": (-3.0, 6.0), "nonneg_K": True, "monotone_K": False, "desc": "K(h) >= 0 and step increments k_j in [-3, 6]"},
        "monotone_nonneg_K": {"k_box": (0.0, 6.0), "nonneg_K": True, "monotone_K": True, "desc": "Monotone non-decreasing cumulative loss 0 <= K(0) <= ... <= K(10), k_j in [0, 6]"},
        "unrestricted_k": {"k_box": None, "nonneg_K": False, "monotone_K": False, "desc": "Completely unrestricted k_j in R"},
    }

    comparison_table = {}
    for reg_nm, rspec in k_reg_specs.items():
        comparison_table[reg_nm] = {"description": rspec["desc"], "by_eps": {}}
        for eps in (0.0, 0.25, 0.50):
            # 1. Sharp population identified set at point estimate
            lo_pt, hi_pt, ok_pt = _solve_lp_bounds_single(
                th_tau_hat, th_y_hat, w_obj, class_name="persistent_box", eps=eps,
                k_box=rspec["k_box"], monotone_K=rspec["nonneg_K"],
            )
            # Note: if monotone_K is True, k_box=(0,6) already enforces k_j >= 0 => K monotone!
            # 2. Gaussian draw-based interval
            g_lo, g_hi, g_inf = [], [], 0
            for bi in range(len(dr_gauss)):
                if rspec["k_box"] is None and abs(dr_gauss[bi, 0]) < 0.05:
                    g_inf += 1; continue
                lb, hb, okb = _solve_lp_bounds_single(
                    dr_gauss[bi, :H1], dr_gauss[bi, H1:], w_obj, class_name="persistent_box", eps=eps,
                    k_box=rspec["k_box"], monotone_K=rspec["nonneg_K"],
                )
                if okb and np.isfinite(lb) and np.isfinite(hb):
                    g_lo.append(lb); g_hi.append(hb)
                else:
                    g_inf += 1

            # 3. Synchronized Webb wild-cluster bootstrap LP projection
            w_lo, w_hi, w_inf = [], [], 0
            for bi in range(len(tau_boot)):
                if rspec["k_box"] is None and abs(tau_boot[bi, 0]) < 0.05:
                    w_inf += 1; continue
                lb, hb, okb = _solve_lp_bounds_single(
                    tau_boot[bi], y_boot[bi], w_obj, class_name="persistent_box", eps=eps,
                    k_box=rspec["k_box"], monotone_K=rspec["nonneg_K"],
                )
                if okb and np.isfinite(lb) and np.isfinite(hb):
                    w_lo.append(lb); w_hi.append(hb)
                else:
                    w_inf += 1

            # 4. Joint simultaneous sup-t confidence-region projection (inner exact LP + certified McCormick outer LP!)
            inner_proj = solve_inner_projection_sup_t(
                th_tau_hat, th_y_hat, tau_lo_sup, tau_hi_sup, y_lo_sup, y_hi_sup, w_obj,
                class_name="persistent_box", eps=eps,
                k_box=rspec["k_box"], nonneg_K=rspec["nonneg_K"], monotone_K=rspec["monotone_K"],
                n_boundary_samples=80, seed=8450,
            )
            b_z_cur = _direct_bound_vec(H1, "persistent_box", eps)
            if rspec["k_box"] is not None:
                outer_proj = solve_certified_mccormick_outer_lp(
                    tau_lo_sup, tau_hi_sup, y_lo_sup, y_hi_sup, w_obj,
                    class_name="persistent_box", eps=eps,
                    k_box=rspec["k_box"], nonneg_K=rspec["nonneg_K"], monotone_K=rspec["monotone_K"],
                )
                tight_proj = solve_tightened_mccormick_outer_lp(
                    tau_lo_sup, tau_hi_sup, y_lo_sup, y_hi_sup, w_obj,
                    class_name="persistent_box", eps=eps,
                    k_box=rspec["k_box"], nonneg_K=rspec["nonneg_K"], monotone_K=rspec["monotone_K"],
                    n_sub_tau0=8, n_sub_tau1=2, obbt_passes=2,
                )
                rec_info = None
            else:
                rec_b = compute_recursive_unrestricted_k_bounds(
                    tau_lo_sup, tau_hi_sup, y_lo_sup, y_hi_sup, b_z_cur, w_obj=w_obj,
                )
                if rec_b["finite"]:
                    # Exact finite recursive coordinate bounds prove compactness whenever 0 not in [tau_lo[0], tau_hi[0]]!
                    # Also attempt LP tightening when bounds stay within numerically well-conditioned range (< 1e7)
                    max_coord = max(max(abs(a), abs(b)) for a, b in rec_b["interval_bounds"])
                    lp_ok = False
                    if max_coord < 1e7:
                        op_u = solve_certified_mccormick_outer_lp(
                            tau_lo_sup, tau_hi_sup, y_lo_sup, y_hi_sup, w_obj,
                            class_name="persistent_box", eps=eps,
                            k_bounds_vec=rec_b["interval_bounds"], nonneg_K=False, monotone_K=False,
                        )
                        tp_u = solve_tightened_mccormick_outer_lp(
                            tau_lo_sup, tau_hi_sup, y_lo_sup, y_hi_sup, w_obj,
                            class_name="persistent_box", eps=eps,
                            k_bounds_vec=rec_b["interval_bounds"], nonneg_K=False, monotone_K=False,
                            n_sub_tau0=8, n_sub_tau1=1, obbt_passes=1,
                        )
                        if op_u["feasible"] and tp_u["feasible"]:
                            outer_proj = op_u
                            tight_proj = tp_u
                            lp_ok = True
                    if not lp_ok:
                        outer_proj = {
                            "feasible": True,
                            "zero_in_impact_box": False,
                            "Kbar_outer_bounds": rec_b["Kbar_interval_bound"],
                        }
                        # Partition [tau_lo[0], tau_hi[0]] into 8 subintervals using exact finite interval recursion
                        edges0 = np.linspace(float(tau_lo_sup[0]), float(tau_hi_sup[0]), 9)
                        lo_u, hi_u = float("inf"), float("-inf")
                        for i0 in range(8):
                            tl_c = tau_lo_sup.copy(); th_c = tau_hi_sup.copy()
                            tl_c[0], th_c[0] = float(edges0[i0]), float(edges0[i0 + 1])
                            rb_c = compute_recursive_unrestricted_k_bounds(tl_c, th_c, y_lo_sup, y_hi_sup, b_z_cur, w_obj=w_obj)
                            if rb_c["finite"] and rb_c["Kbar_interval_bound"] is not None:
                                lo_u = min(lo_u, rb_c["Kbar_interval_bound"][0])
                                hi_u = max(hi_u, rb_c["Kbar_interval_bound"][1])
                        tight_proj = {
                            "feasible": True,
                            "zero_in_impact_box": False,
                            "Kbar_outer_bounds": [round(lo_u, 3), round(hi_u, 3)],
                        }
                    rec_info = {
                        "finite": True,
                        "a_min_abs_tau0": rec_b["a_min_abs_tau0"],
                        "B_0": round(rec_b["symmetric_B"][0], 3),
                        "B_5": round(rec_b["symmetric_B"][5], 3),
                        "B_10": round(rec_b["symmetric_B"][10], 3),
                        "Kbar_interval_bound": rec_b["Kbar_interval_bound"],
                        "Kbar_symmetric_bound": rec_b["Kbar_symmetric_bound"],
                    }
                else:
                    outer_proj = {"feasible": True, "zero_in_impact_box": True, "Kbar_outer_bounds": ["-inf", "+inf"]}
                    tight_proj = {"feasible": True, "zero_in_impact_box": True, "Kbar_outer_bounds": ["-inf", "+inf"]}
                    rec_info = {"finite": False, "a_min_abs_tau0": 0.0}

            w_red_pct = None
            ob = outer_proj.get("Kbar_outer_bounds")
            tb = tight_proj.get("Kbar_outer_bounds")
            if isinstance(ob, list) and isinstance(tb, list) and all(isinstance(x, (int, float)) for x in ob + tb):
                w_std = ob[1] - ob[0]
                w_tgt = tb[1] - tb[0]
                if w_std > 1e-9:
                    w_red_pct = round(100.0 * (w_std - w_tgt) / w_std, 2)

            comparison_table[reg_nm]["by_eps"][f"eps_{eps:.2f}"] = {
                "sharp_point_id_set": [round(lo_pt, 3), round(hi_pt, 3)] if ok_pt else None,
                "gaussian_draw_ci90": [round(float(np.quantile(g_lo, 0.05)), 3), round(float(np.quantile(g_hi, 0.95)), 3)] if len(g_lo) >= 20 else None,
                "gaussian_infeasible_pct": round(100.0 * g_inf / len(dr_gauss), 2),
                "webb_bootstrap_ci90": [round(float(np.quantile(w_lo, 0.05)), 3), round(float(np.quantile(w_hi, 0.95)), 3)] if len(w_lo) >= 20 else None,
                "webb_infeasible_pct": round(100.0 * w_inf / len(tau_boot), 2),
                "supt_projection_inner": inner_proj["Kbar_inner_bounds"],
                "supt_projection_certified_outer": outer_proj["Kbar_outer_bounds"],
                "supt_projection_certified_outer_tight": tight_proj["Kbar_outer_bounds"],
                "outer_width_reduction_pct": w_red_pct,
                "unrestricted_recursive_bounds": rec_info,
                "zero_in_impact_supt_box": bool(tau_lo_sup[0] <= 0.0 <= tau_hi_sup[0]),
            }

    # Empirical calibration of direct-effect bound eps relative to observed historical GDP responses!
    # Show what eps = 0.10, 0.25, 0.50% GDP represent as % of Year-1 GDP loss (-0.89%), Peak GDP loss (-1.75%),
    # 10-yr GDP loss (-1.36%), and WEO forecast-control GDP shift (~0.45% GDP)!
    gdp_h1 = abs(float(th_y_hat[1]))
    gdp_peak = float(np.max(np.abs(th_y_hat)))
    gdp_h10 = abs(float(th_y_hat[10]))
    eps_calibration = {
        "ref_afg_gdp_h1_abs_pct": round(gdp_h1, 3),
        "ref_afg_gdp_peak_abs_pct": round(gdp_peak, 3),
        "ref_afg_gdp_h10_abs_pct": round(gdp_h10, 3),
        "ref_weo_forecast_shift_h1_pct": 0.45,
        "benchmarks": [
            {
                "eps_pct_gdp": e,
                "pct_of_h1_gdp_loss": round(100.0 * e / max(gdp_h1, 1e-6), 1),
                "pct_of_peak_gdp_loss": round(100.0 * e / max(gdp_peak, 1e-6), 1),
                "pct_of_h10_gdp_loss": round(100.0 * e / max(gdp_h10, 1e-6), 1),
            }
            for e in (0.10, 0.25, 0.50, 1.00)
        ],
    }

    # Explicit contrast: Fixed-weight linearized fiscal score SFR_lin(tau) = 1 - tau * Kbar_10
    # vs. Nonlinear structural score SFR_nl(tau) = 1 - tau * Phi'(tau) * Kbar_10(tau) with endogenous output weights!
    k_exact = np.linalg.solve(_toeplitz_lower(th_tau_hat), -th_y_hat)
    K_exact = np.cumsum(k_exact)
    Kbar_fixed = float(w_obj @ K_exact)
    tau0 = 0.36
    gamma_med = 1.019
    lin_vs_nonlin_sfr = []
    for tau_pct in (20.0, 25.0, 30.0, 36.0, 40.0, 45.0):
        tc = tau_pct / 100.0
        sfr_fixed_lin = 1.0 - tc * Kbar_fixed
        # Endogenous output weights under linear Phi(tau) = 100*(tau - tau0)
        dphi_lin = 100.0 * (tc - tau0)
        lw_lin = np.log(disc) - dphi_lin * (K_exact / 100.0)
        lw_lin -= np.max(lw_lin)
        w_lin = np.exp(lw_lin); w_lin /= np.sum(w_lin)
        sfr_endog_lin = 1.0 - tc * float(w_lin @ K_exact)
        # Endogenous output weights under quadratic Phi(tau) with gamma = 1.019
        dphi_q = 100.0 * ((tc - tau0) + 0.5 * gamma_med * (tc ** 2 - tau0 ** 2)) / (1.0 + gamma_med * tau0)
        dphi_qp = (1.0 + gamma_med * tc) / (1.0 + gamma_med * tau0)
        lw_q = np.log(disc) - dphi_q * (K_exact / 100.0)
        lw_q -= np.max(lw_q)
        w_q = np.exp(lw_q); w_q /= np.sum(w_q)
        sfr_endog_quad = 1.0 - tc * dphi_qp * float(w_q @ K_exact)
        lin_vs_nonlin_sfr.append({
            "tau_pct": tau_pct,
            "SFR_fixed_weight_linear": round(sfr_fixed_lin, 4),
            "SFR_endog_weight_linear": round(sfr_endog_lin, 4),
            "SFR_endog_weight_quad_gamma102": round(sfr_endog_quad, 4),
            "gap_fixed_vs_quad": round(sfr_fixed_lin - sfr_endog_quad, 4),
        })

    return {
        "q_supt_90_22dim": round(q_supt_90, 3),
        "q_pointwise_90_df15": round(q_pt_90, 3),
        "impact_tau_supt_90_interval": [round(float(tau_lo_sup[0]), 3), round(float(tau_hi_sup[0]), 3)],
        "inference_method_comparison": comparison_table,
        "eps_empirical_calibration": eps_calibration,
        "fixed_linear_vs_nonlinear_endogenous_SFR": lin_vs_nonlin_sfr,
    }


# ---------------------------------------------------------------------------
# Priority 3B: Synthetic Panel Monte Carlo Coverage & Weak-Identification Benchmark
# ---------------------------------------------------------------------------

def _simulate_mc_panel_and_evaluate(
    *,
    G: int,
    T_years: int,
    pass_through_level: float,
    direct_mode: str,
    direct_eps_true: float,
    eps_assumed: float,
    ar_phi: float,
    kernel_shape: str,
    confound_bias: float,
    n_mc: int,
    seed: int,
    tau_eval: float = 0.40,
    K_true_override: list[float] | None = None,
    include_tight: bool = False,
    n_draw_mc: int = 60,
    n_inner_samples: int = 20,
) -> dict[str, Any]:
    """Synthetic panel Monte Carlo DGP with known ground-truth mediated kernel k_true,
    evaluating empirical box coverage, coverage of Kbar_true AND simultaneous coverage of the
    entire population identified set, resolved true-sign power, false fiscal-sign rate,
    indeterminate rate, median width, and runtime across:
      (1) Gaussian-draw LP quantile interval
      (2) Synchronized Webb wild-cluster bootstrap LP projection
      (3) Joint simultaneous sup-t confidence-region projection (inner exact, standard McCormick outer,
          and optionally subdivided + OBBT tightened certified McCormick outer)."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    t0 = time.time()
    H_mc = 5  # 6 horizons h=0..5
    H1 = H_mc + 1
    disc = (0.96 * np.exp(0.015)) ** np.arange(H1, dtype=float)
    w_obj = disc / np.sum(disc)

    th_tau_true = pass_through_level * (0.92 ** np.arange(H1, dtype=float))
    if K_true_override is not None:
        K_true = np.asarray(K_true_override, dtype=float)
    elif kernel_shape == "increasing":
        K_true = np.array([0.8, 1.4, 1.9, 2.3, 2.6, 2.8], dtype=float)
    elif kernel_shape == "recovering":
        K_true = np.array([1.2, 2.4, 2.6, 2.0, 1.5, 1.1], dtype=float)
    else:  # nonmonotonic hump
        K_true = np.array([0.6, 1.8, 2.8, 2.2, 2.5, 2.9], dtype=float)
    k_true = np.diff(np.concatenate([[0.0], K_true]))
    Kbar_true = float(w_obj @ K_true)
    sfr_true_val = 1.0 - tau_eval * Kbar_true
    sfr_true_pos = bool(sfr_true_val > 0.0)

    if direct_mode == "absent":
        zeta_true = np.zeros(H1)
    elif direct_mode == "transitory":
        zeta_true = direct_eps_true * (0.70 ** np.arange(H1, dtype=float))
    else:  # persistent
        zeta_true = np.full(H1, direct_eps_true, dtype=float)

    th_y_true = -(_toeplitz_lower(th_tau_true) @ k_true) - zeta_true

    # Precompute sharp population identified set at true (th_tau_true, th_y_true)
    pop_lo, pop_hi, _ = _solve_lp_bounds_single(
        th_tau_true, th_y_true, w_obj, class_name="persistent_box", eps=eps_assumed, k_box=(-3.0, 6.0), monotone_K=True,
    )
    pop_sfr_lo = 1.0 - tau_eval * pop_hi
    pop_sfr_hi = 1.0 - tau_eval * pop_lo

    method_keys = ("gauss", "webb", "supt_inner", "supt_outer", "supt_outer_tight") if include_tight else ("gauss", "webb", "supt_inner", "supt_outer")

    rng = np.random.default_rng(seed)
    box_cov_count = 0
    cov_true = {m: 0 for m in method_keys}
    cov_idset = {m: 0 for m in method_keys}
    widths = {m: [] for m in method_keys}
    resolved_correct = {m: 0 for m in method_keys}
    false_sign = {m: 0 for m in method_keys}
    n_valid = {m: 0 for m in method_keys}
    timings = {m: 0.0 for m in method_keys}

    k_box = (-3.0, 6.0)

    def _record(mkey: str, lo_v: float, hi_v: float) -> None:
        n_valid[mkey] += 1
        cov_true[mkey] += int(lo_v - 1e-6 <= Kbar_true <= hi_v + 1e-6)
        cov_idset[mkey] += int(lo_v - 1e-6 <= pop_lo and hi_v + 1e-6 >= pop_hi)
        widths[mkey].append(hi_v - lo_v)
        cert_pos = (1.0 - tau_eval * hi_v) > 0.0
        cert_neg = (1.0 - tau_eval * lo_v) < 0.0
        if (cert_pos and sfr_true_pos) or (cert_neg and not sfr_true_pos):
            resolved_correct[mkey] += 1
        elif (cert_pos and not sfr_true_pos) or (cert_neg and sfr_true_pos):
            false_sign[mkey] += 1

    for rep in range(n_mc):
        burn = 10
        T_tot = burn + T_years + H1 + 2
        s_shock = np.where(rng.random((G, T_tot)) < 0.25, rng.exponential(0.8, size=(G, T_tot)), 0.0)
        u_conf = rng.standard_normal((G, T_tot))
        if confound_bias > 0:
            s_shock = np.maximum(s_shock + 0.35 * confound_bias * u_conf, 0.0)

        e_tau = np.zeros((G, T_tot)); e_y = np.zeros((G, T_tot))
        for t in range(1, T_tot):
            e_tau[:, t] = ar_phi * e_tau[:, t - 1] + 0.45 * rng.standard_normal(G)
            e_y[:, t] = ar_phi * e_y[:, t - 1] + 1.15 * rng.standard_normal(G) - confound_bias * u_conf[:, t]

        tau_lvl = e_tau.copy()
        y_lvl = e_y.copy()
        for h in range(H1):
            tau_lvl[:, h:] += th_tau_true[h] * s_shock[:, : T_tot - h]
            y_lvl[:, h:] += th_y_true[h] * s_shock[:, : T_tot - h]

        idx_t = np.arange(burn, burn + T_years)
        th_t_hat = np.zeros(H1); th_y_hat = np.zeros(H1)
        infl_t = np.zeros((G, H1)); infl_y = np.zeros((G, H1))
        for h in range(H1):
            # Include Teulings-Zubanov leads s_{t+1..t+h} & lags s_{t-1..t-H1} under country FE
            # to eliminate finite-T fixed-effect Nickell bias cleanly
            shifts = [0] + list(range(1, h + 1)) + list(range(-1, -H1 - 1, -1))
            X_list = [s_shock[:, idx_t + sh] for sh in shifts]
            X_list = [x - x.mean(axis=1, keepdims=True) for x in X_list]
            X_3d = np.stack(X_list, axis=-1)
            p_x = X_3d.shape[-1]
            X_2d = X_3d.reshape(-1, p_x)
            XtX_inv = np.linalg.pinv(X_2d.T @ X_2d, rcond=1e-10)
            v0 = XtX_inv[0, :]
            dof_f = np.sqrt((G / max(G - 1, 1)) * ((G * T_years - 1) / max(G * T_years - G - p_x, 1)))
            dt_h = tau_lvl[:, idx_t + h] - tau_lvl[:, idx_t - 1]
            dy_h = y_lvl[:, idx_t + h] - y_lvl[:, idx_t - 1]
            dt_dm = (dt_h - dt_h.mean(axis=1, keepdims=True)).reshape(-1)
            dy_dm = (dy_h - dy_h.mean(axis=1, keepdims=True)).reshape(-1)
            bt_all = XtX_inv @ (X_2d.T @ dt_dm)
            by_all = XtX_inv @ (X_2d.T @ dy_dm)
            th_t_hat[h] = float(bt_all[0]); th_y_hat[h] = float(by_all[0])
            rt = (dt_dm - X_2d @ bt_all).reshape(G, T_years)
            ry = (dy_dm - X_2d @ by_all).reshape(G, T_years)
            infl_t[:, h] = dof_f * np.einsum("p,gtp,gt->g", v0, X_3d, rt)
            infl_y[:, h] = dof_f * np.einsum("p,gtp,gt->g", v0, X_3d, ry)

        infl_all = np.hstack([infl_t, infl_y])  # (G, 2*H1)
        V_hat = infl_all.T @ infl_all
        V_hat = 0.5 * (V_hat + V_hat.T)
        ev, evec = np.linalg.eigh(V_hat)
        V_pd = (evec * np.maximum(ev, 1e-6)) @ evec.T
        se_all = np.sqrt(np.diag(V_pd))
        se_t, se_y = se_all[:H1], se_all[H1:]

        # Method 1: Gaussian draws
        ts = time.time()
        dr_g = rng.multivariate_normal(np.concatenate([th_t_hat, th_y_hat]), V_pd, size=n_draw_mc)
        gl, gh = [], []
        for bi in range(n_draw_mc):
            lb, hb, ok = _solve_lp_bounds_single(dr_g[bi, :H1], dr_g[bi, H1:], w_obj, class_name="persistent_box", eps=eps_assumed, k_box=k_box, monotone_K=True)
            if ok: gl.append(lb); gh.append(hb)
        timings["gauss"] += time.time() - ts
        if len(gl) >= 10:
            _record("gauss", float(np.quantile(gl, 0.05)), float(np.quantile(gh, 0.95)))

        # Method 2: Synchronized Webb wild-cluster bootstrap LP projection
        ts = time.time()
        W_b = rng.choice(WEBB_WEIGHTS, size=(n_draw_mc, G))
        tb = th_t_hat[None, :] + W_b @ infl_t
        yb = th_y_hat[None, :] + W_b @ infl_y
        wl, wh = [], []
        for bi in range(n_draw_mc):
            lb, hb, ok = _solve_lp_bounds_single(tb[bi], yb[bi], w_obj, class_name="persistent_box", eps=eps_assumed, k_box=k_box, monotone_K=True)
            if ok: wl.append(lb); wh.append(hb)
        timings["webb"] += time.time() - ts
        if len(wl) >= 10:
            _record("webb", float(np.quantile(wl, 0.05)), float(np.quantile(wh, 0.95)))

        # Simultaneous 90% Studentized sup-t box over 2*H1 responses (small-cluster df = G - 1)!
        W_cal = rng.choice(WEBB_WEIGHTS, size=(500, G))
        raw_cal = W_cal @ infl_all
        se_cal = np.sqrt(np.maximum((W_cal ** 2) @ (infl_all ** 2) - (raw_cal ** 2) / G, 1e-12)) * np.sqrt(G / max(G - 1, 1))
        T_cal = np.max(np.abs(raw_cal / se_cal), axis=1)
        q_sup = float(np.quantile(T_cal, 0.90))
        tlo, thi = th_t_hat - q_sup * se_t, th_t_hat + q_sup * se_t
        ylo, yhi = th_y_hat - q_sup * se_y, th_y_hat + q_sup * se_y

        in_box = bool(
            np.all((tlo <= th_tau_true) & (th_tau_true <= thi))
            and np.all((ylo <= th_y_true) & (th_y_true <= yhi))
        )
        box_cov_count += int(in_box)

        # Method 3a: Inner sup-t projection
        ts = time.time()
        ip = solve_inner_projection_sup_t(
            th_t_hat, th_y_hat, tlo, thi, ylo, yhi, w_obj,
            class_name="persistent_box", eps=eps_assumed, k_box=k_box, nonneg_K=True,
            n_boundary_samples=n_inner_samples, seed=seed + rep,
        )
        timings["supt_inner"] += time.time() - ts
        if ip["feasible"]:
            _record("supt_inner", ip["Kbar_inner_bounds"][0], ip["Kbar_inner_bounds"][1])

        # Method 3b: Standard Certified McCormick outer LP projection
        ts = time.time()
        op = solve_certified_mccormick_outer_lp(
            tlo, thi, ylo, yhi, w_obj,
            class_name="persistent_box", eps=eps_assumed, k_box=k_box, nonneg_K=True,
        )
        timings["supt_outer"] += time.time() - ts
        if op["feasible"]:
            _record("supt_outer", op["Kbar_outer_bounds"][0], op["Kbar_outer_bounds"][1])

        # Method 3c: Tightened Certified McCormick outer LP projection (subdivided tau_0 + OBBT)
        if include_tight:
            ts = time.time()
            tp = solve_tightened_mccormick_outer_lp(
                tlo, thi, ylo, yhi, w_obj,
                class_name="persistent_box", eps=eps_assumed, k_box=k_box, nonneg_K=True,
                n_sub_tau0=4, n_sub_tau1=1, obbt_passes=1,
            )
            timings["supt_outer_tight"] += time.time() - ts
            if tp["feasible"]:
                _record("supt_outer_tight", tp["Kbar_outer_bounds"][0], tp["Kbar_outer_bounds"][1])

    out_m = {}
    for m in method_keys:
        nv = max(n_valid[m], 1)
        rc = resolved_correct[m] / nv
        fs = false_sign[m] / nv
        out_m[m] = {
            "coverage_true_Kbar": round(cov_true[m] / nv, 3),
            "coverage_full_id_set": round(cov_idset[m] / nv, 3),
            "resolved_correct_sign_rate": round(rc, 3),
            "false_sign_rate": round(fs, 3),
            "indeterminate_rate": round(max(1.0 - rc - fs, 0.0), 3),
            "median_width": round(float(np.median(widths[m])), 3) if widths[m] else None,
            "feasibility_rate": round(n_valid[m] / n_mc, 3),
            "avg_ms_per_rep": round(1000.0 * timings[m] / n_mc, 1),
        }
    return {
        "config": {
            "G": G, "pass_through": pass_through_level, "direct_mode": direct_mode,
            "direct_eps_true": direct_eps_true, "eps_assumed": eps_assumed,
            "ar_phi": ar_phi, "kernel_shape": kernel_shape, "confound_bias": confound_bias,
            "tau_eval": tau_eval, "n_mc": n_mc,
        },
        "box_coverage_12dim": round(box_cov_count / n_mc, 3),
        "Kbar_true": round(Kbar_true, 3),
        "SFR_true": round(sfr_true_val, 3),
        "pop_id_set": [round(pop_lo, 3), round(pop_hi, 3)],
        "pop_sfr_id_set": [round(pop_sfr_lo, 3), round(pop_sfr_hi, 3)],
        "methods": out_m,
        "elapsed_s": round(time.time() - t0, 1),
    }


def _mc_scenario_worker(args: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any]]:
    nm, kw = args
    return nm, _simulate_mc_panel_and_evaluate(**kw)


def run_priority3_monte_carlo_benchmark() -> dict[str, Any]:
    """Run targeted synthetic Monte Carlo coverage & weak-identification benchmark spanning all
    six design dimensions: clusters G, pass-through strength, direct effects,
    temporal dependence, kernel shape, and confounding (14 scenarios x 80 reps, parallelized)."""
    print("[Priority 3B] Running synthetic Monte Carlo coverage & weak-ID benchmark (14 scenarios x 80 reps, parallel)...")
    scenarios = [
        ("1_baseline_G16_mod_PT", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("2_clusters_G10", dict(G=10, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("3_clusters_G30", dict(G=30, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("4_clusters_G50", dict(G=50, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("5_strong_PT_070", dict(G=16, T_years=35, pass_through_level=0.70, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("6_weak_PT_020", dict(G=16, T_years=35, pass_through_level=0.20, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("7_nearzero_PT_005", dict(G=16, T_years=35, pass_through_level=0.05, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("8_direct_absent", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="absent", direct_eps_true=0.0, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("9_direct_persistent", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="persistent", direct_eps_true=0.30, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0)),
        ("10_weak_AR_020", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.20, kernel_shape="increasing", confound_bias=0.0)),
        ("11_strong_AR_075", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.75, kernel_shape="increasing", confound_bias=0.0)),
        ("12_kernel_recovering", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="recovering", confound_bias=0.0)),
        ("13_kernel_nonmonotonic", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="nonmonotonic", confound_bias=0.0)),
        ("14_bounded_confounding", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.35)),
    ]

    jobs = [(nm, {**cfg, "n_mc": 80, "seed": 8600 + 37 * idx_s, "include_tight": True}) for idx_s, (nm, cfg) in enumerate(scenarios)]
    raw_res: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=min(int(os.environ.get("LAFFER_WORKERS","2")), min(14, os.cpu_count() or 4)), mp_context=mp.get_context("spawn")) as ex:
        for nm, r in ex.map(_mc_scenario_worker, jobs):
            raw_res[nm] = r

    results = {nm: raw_res[nm] for nm, _ in scenarios}
    for nm, r in results.items():
        m = r["methods"]
        print(
            f"  [MC80 {nm:24s}] box={r['box_coverage_12dim']:.2f} | cov(G/W/Si/So/St)="
            f"{m['gauss']['coverage_true_Kbar']:.2f}/{m['webb']['coverage_true_Kbar']:.2f}/"
            f"{m['supt_inner']['coverage_true_Kbar']:.2f}/{m['supt_outer']['coverage_true_Kbar']:.2f}/{m['supt_outer_tight']['coverage_true_Kbar']:.2f} | "
            f"w={m['supt_inner']['median_width']}/{m['supt_outer_tight']['median_width']}/{m['supt_outer']['median_width']}",
            flush=True,
        )
    return results


def run_priority3c_500rep_informativeness_benchmark() -> dict[str, Any]:
    """High-precision 500-replication Monte Carlo suite across 6 targeted regimes evaluating:
      (i) underlying 12-dim confidence-box empirical coverage,
      (ii) coverage of Kbar_true AND simultaneous coverage of the full sharp identified set,
      (iii) correctly resolved fiscal sign power vs. false-sign & indeterminate rates,
      (iv) width reduction of subdivided + OBBT tightened certified McCormick outer projection."""
    print("[Priority 3C] Running 500-rep Monte Carlo coverage & sign-resolution power suite (6 designs x 500 reps)...")
    K_pos = [0.6, 1.0, 1.3, 1.5, 1.7, 1.8]
    K_neg = [1.5, 2.5, 3.2, 3.6, 3.9, 4.1]
    designs = [
        ("1_clear_pos_SFR_tau25", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.20, eps_assumed=0.25, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0, tau_eval=0.25, K_true_override=K_pos)),
        ("2_clear_neg_SFR_tau60", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.20, eps_assumed=0.25, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0, tau_eval=0.60, K_true_override=K_neg)),
        ("3_nearzero_SFR_tau50", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0, tau_eval=0.50, K_true_override=None)),
        ("4_small_G10_pos_tau25", dict(G=10, T_years=35, pass_through_level=0.45, direct_mode="transitory", direct_eps_true=0.20, eps_assumed=0.25, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0, tau_eval=0.25, K_true_override=K_pos)),
        ("5_weak_PT020_pos_tau25", dict(G=16, T_years=35, pass_through_level=0.20, direct_mode="transitory", direct_eps_true=0.20, eps_assumed=0.25, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0, tau_eval=0.25, K_true_override=K_pos)),
        ("6_persist_direct_tau25", dict(G=16, T_years=35, pass_through_level=0.45, direct_mode="persistent", direct_eps_true=0.25, eps_assumed=0.35, ar_phi=0.50, kernel_shape="increasing", confound_bias=0.0, tau_eval=0.25, K_true_override=K_pos)),
    ]

    # Split each 500-rep design across 4 sub-chunks (24 parallel workers on 64-core host -> ~45s total!)
    chunk_jobs = []
    n_chunks = 4
    reps_per_chunk = 125
    for idx_s, (nm, cfg) in enumerate(designs):
        for ci in range(n_chunks):
            chunk_jobs.append((
                f"{nm}__c{ci}",
                {
                    **cfg,
                    "n_mc": reps_per_chunk,
                    "seed": 9500 + 1000 * idx_s + 71 * ci,
                    "include_tight": True,
                    "n_draw_mc": 40,
                    "n_inner_samples": 12,
                },
            ))

    chunk_out: dict[str, dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=min(int(os.environ.get("LAFFER_WORKERS","2")), min(24, os.cpu_count() or 4)), mp_context=mp.get_context("spawn")) as ex:
        for cnm, r in ex.map(_mc_scenario_worker, chunk_jobs):
            chunk_out[cnm] = r

    results = {}
    for nm, cfg in designs:
        chunks = [chunk_out[f"{nm}__c{ci}"] for ci in range(n_chunks)]
        tot_n = sum(c["config"]["n_mc"] for c in chunks)
        mkeys = list(chunks[0]["methods"].keys())
        agg_m = {}
        for mk in mkeys:
            # Exact weighted aggregation across equal-size 125-rep chunks
            tot_v = sum(c["methods"][mk]["feasibility_rate"] * c["config"]["n_mc"] for c in chunks)
            denom = max(tot_v, 1.0)
            agg_m[mk] = {
                "coverage_true_Kbar": round(sum(c["methods"][mk]["coverage_true_Kbar"] * c["methods"][mk]["feasibility_rate"] * c["config"]["n_mc"] for c in chunks) / denom, 3),
                "coverage_full_id_set": round(sum(c["methods"][mk]["coverage_full_id_set"] * c["methods"][mk]["feasibility_rate"] * c["config"]["n_mc"] for c in chunks) / denom, 3),
                "resolved_correct_sign_rate": round(sum(c["methods"][mk]["resolved_correct_sign_rate"] * c["methods"][mk]["feasibility_rate"] * c["config"]["n_mc"] for c in chunks) / denom, 3),
                "false_sign_rate": round(sum(c["methods"][mk]["false_sign_rate"] * c["methods"][mk]["feasibility_rate"] * c["config"]["n_mc"] for c in chunks) / denom, 3),
                "indeterminate_rate": round(sum(c["methods"][mk]["indeterminate_rate"] * c["methods"][mk]["feasibility_rate"] * c["config"]["n_mc"] for c in chunks) / denom, 3),
                "median_width": round(float(np.median([c["methods"][mk]["median_width"] for c in chunks if c["methods"][mk]["median_width"] is not None])), 3),
                "feasibility_rate": round(tot_v / tot_n, 3),
                "avg_ms_per_rep": round(float(np.mean([c["methods"][mk]["avg_ms_per_rep"] for c in chunks])), 1),
            }
        results[nm] = {
            "config": {**chunks[0]["config"], "n_mc": tot_n},
            "box_coverage_12dim": round(sum(c["box_coverage_12dim"] * c["config"]["n_mc"] for c in chunks) / tot_n, 3),
            "Kbar_true": chunks[0]["Kbar_true"],
            "SFR_true": chunks[0]["SFR_true"],
            "pop_id_set": chunks[0]["pop_id_set"],
            "pop_sfr_id_set": chunks[0]["pop_sfr_id_set"],
            "methods": agg_m,
            "elapsed_s": round(max(c["elapsed_s"] for c in chunks), 1),
        }
        r = results[nm]
        m = r["methods"]
        print(
            f"  [MC500 {nm:24s}] box={r['box_coverage_12dim']:.3f} | "
            f"id_cov(Si/St/So)={m['supt_inner']['coverage_full_id_set']:.3f}/{m['supt_outer_tight']['coverage_full_id_set']:.3f}/{m['supt_outer']['coverage_full_id_set']:.3f} | "
            f"pwr(W/Si/St/So)={m['webb']['resolved_correct_sign_rate']:.3f}/{m['supt_inner']['resolved_correct_sign_rate']:.3f}/{m['supt_outer_tight']['resolved_correct_sign_rate']:.3f}/{m['supt_outer']['resolved_correct_sign_rate']:.3f} | "
            f"false(W/St)={m['webb']['false_sign_rate']:.3f}/{m['supt_outer_tight']['false_sign_rate']:.3f} | "
            f"w(Si/St/So)={m['supt_inner']['median_width']}/{m['supt_outer_tight']['median_width']}/{m['supt_outer']['median_width']}",
            flush=True,
        )
    return results


# ---------------------------------------------------------------------------
# Priority 5 + Priority 6 Single-Peakedness: True Common-Continuation Sharpness Audit
# ---------------------------------------------------------------------------

def run_priority5_common_continuation_sharpness(
    core16: pd.DataFrame, draws: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Rigorous verification of common-continuation sharpness vs. conservative draw-wise envelopes:
      1. Parameterize K^{(b)}(t; a) = K_lo^{(b)}(t) + a_t [K_hi^{(b)}(t) - K_lo^{(b)}(t)] with
         the EXACT SAME vector a in [0,1]^{20} shared across ALL D = 1,200 draws.
      2. Test pure common endpoint rules a == 0 (fast mean reversion) and a == 1 (sluggish drag)
         explicitly as direct sharpness witnesses, AND run coordinate-descent optimization over
         common a in [0,1]^{20} whenever an endpoint does not exactly match the draw-wise Dinkelbach
         bound — explicitly reporting WHICH bounds are sharp (witnessed by a common rule!) and
         WHICH (if any) are strictly conservative!
      3. Sensitivity sweep over continuation half-life HL in {3, 5, 10, 20}, slope cap multiplier,
         maximum persistence rho_max in {0.70, 0.82, 0.90}, and smoothness restriction |dK| <= delta.
      4. Priority 6 Fiscal-Score Single-Peakedness Audit across all 1,200 draws x 16 countries!"""
    print("[Priority 5] Running common-continuation sharpness witness, sensitivity sweep & single-peakedness audit...")
    countries = sorted(core16["iso3"].unique().tolist())
    alpha_c = (1.0 - core16.groupby("iso3")["labsh"].mean()).reindex(countries).to_numpy(float)
    tau_2023 = core16[core16["year"] == 2023].set_index("iso3")["tax_total"].reindex(countries).to_numpy(float) / 100.0
    beta, g0, tau0 = 0.96, 0.015, 0.36
    disc30 = (beta * np.exp(g0)) ** np.arange(31, dtype=float)

    idx = np.linspace(0, len(draws["gamma"]) - 1, 1200, dtype=int)
    dphi_u = np.zeros(31, dtype=float); dphi_u[0] = 1.0
    fac30 = _simulate_factor_irf_np(
        draws["phi_ar"][idx], draws["lam_conv"][idx], draws["rho"][idx],
        draws["theta_imp"][idx], draws["theta_mem"][idx], draws["theta_lvl"][idx],
        dphi_u, s_scale=1.0,
    )
    gamma = draws["gamma"][idx]
    s_i = draws["s_i"][idx]
    D = len(gamma)

    def _eval_config(hl_yr: float, slope_mult: float, floor_mult: float, rho_max: float, smooth_cap: float | None = None) -> dict[str, Any]:
        lam_max = np.log(2.0) / hl_yr
        dt20 = np.arange(1, 21, dtype=float)
        decay20 = np.exp(-lam_max * dt20)
        drag20 = np.cumsum(rho_max ** np.arange(20, dtype=float))

        by_c = {}
        n_pos_draw, n_amb_draw, n_neg_draw = 0, 0, 0
        n_pos_comm, n_amb_comm, n_neg_comm = 0, 0, 0
        n_sharp_lo_endpoint, n_sharp_hi_endpoint = 0, 0
        n_strictly_conservative = 0

        for ci, iso in enumerate(countries):
            ac = alpha_c[ci]
            tc = float(tau_2023[ci])
            kc = -s_i[:, ci:ci + 1] * (fac30[:, :, 1] + ac * fac30[:, :, 0] + (1.0 - ac) * (fac30[:, :, 2] + fac30[:, :, 3])) / 100.0
            k10_all = kc[:, :11]
            k10 = kc[:, 10:11]
            sl10 = np.maximum(slope_mult * (kc[:, 10:11] - kc[:, 8:9]), floor_mult * np.abs(k10))
            raw_lo = k10 * decay20[None, :]
            raw_hi = k10 + sl10 * drag20[None, :]
            if smooth_cap is not None:
                # Impose max annual change |K(t) - K(t-1)| <= smooth_cap * |K(10)|
                max_step = smooth_cap * np.abs(k10) * dt20[None, :]
                raw_lo = np.maximum(raw_lo, k10 - max_step)
                raw_hi = np.minimum(raw_hi, k10 + max_step)
            lo_t = np.minimum(raw_lo, raw_hi)
            hi_t = np.maximum(raw_lo, raw_hi)

            dphi_c = 100.0 * ((tc - tau0) + 0.5 * gamma * (tc ** 2 - tau0 ** 2)) / (1.0 + gamma * tau0)
            dphi_p = _dphi_tilde_quad(tc, gamma, tau0=tau0)

            # 1. Exact draw-wise Dinkelbach bounds (outer conservative envelope)
            kb_min = np.zeros(D); kb_max = np.zeros(D)
            for di in range(D):
                rd = exact_dinkelbach_continuation_bounds(k10_all[di], lo_t[di], hi_t[di], float(dphi_c[di]), disc30)
                kb_min[di] = rd["kbar_min"]; kb_max[di] = rd["kbar_max"]
            p_draw_lo = float(np.mean((1.0 - tc * dphi_p * kb_max) > 0.0))
            p_draw_hi = float(np.mean((1.0 - tc * dphi_p * kb_min) > 0.0))

            # 2. Pure common endpoint rules a == 0 (all K_lo) and a == 1 (all K_hi)
            def _p_common(a_vec: np.ndarray) -> float:
                tail = lo_t + a_vec[None, :] * (hi_t - lo_t)
                kfull = np.hstack([k10_all, tail])
                lw = np.log(disc30)[None, :] - dphi_c[:, None] * kfull
                lw -= np.max(lw, axis=1, keepdims=True)
                w = np.exp(lw); w /= np.sum(w, axis=1, keepdims=True)
                kb = np.sum(w * kfull, axis=1)
                return float(np.mean((1.0 - tc * dphi_p * kb) > 0.0))

            p_a0 = _p_common(np.zeros(20))
            p_a1 = _p_common(np.ones(20))
            p_comm_lo = min(p_a0, p_a1)
            p_comm_hi = max(p_a0, p_a1)
            witness_lo = "a==1 (sluggish)" if p_a1 <= p_a0 else "a==0 (fast_reversion)"
            witness_hi = "a==0 (fast_reversion)" if p_a0 >= p_a1 else "a==1 (sluggish)"

            # If endpoint doesn't match draw-wise bound, run coordinate descent over a in [0,1]^20!
            if abs(p_comm_lo - p_draw_lo) > 1e-9:
                a_best = np.ones(20) if p_a1 <= p_a0 else np.zeros(20)
                for _ in range(2):
                    for t_idx in range(20):
                        for val in (0.0, 0.25, 0.5, 0.75, 1.0):
                            a_try = a_best.copy(); a_try[t_idx] = val
                            pv = _p_common(a_try)
                            if pv < p_comm_lo:
                                p_comm_lo = pv; a_best = a_try; witness_lo = "interior_common_a"
            if abs(p_comm_hi - p_draw_hi) > 1e-9:
                a_best = np.zeros(20) if p_a0 >= p_a1 else np.ones(20)
                for _ in range(2):
                    for t_idx in range(20):
                        for val in (0.0, 0.25, 0.5, 0.75, 1.0):
                            a_try = a_best.copy(); a_try[t_idx] = val
                            pv = _p_common(a_try)
                            if pv > p_comm_hi:
                                p_comm_hi = pv; a_best = a_try; witness_hi = "interior_common_a"

            sharp_lo = abs(p_comm_lo - p_draw_lo) < 1e-9
            sharp_hi = abs(p_comm_hi - p_draw_hi) < 1e-9
            n_sharp_lo_endpoint += int(sharp_lo and witness_lo.startswith("a=="))
            n_sharp_hi_endpoint += int(sharp_hi and witness_hi.startswith("a=="))
            if not (sharp_lo and sharp_hi):
                n_strictly_conservative += 1

            if p_draw_lo >= 0.80: n_pos_draw += 1
            elif p_draw_hi <= 0.20: n_neg_draw += 1
            else: n_amb_draw += 1
            if p_comm_lo >= 0.80: n_pos_comm += 1
            elif p_comm_hi <= 0.20: n_neg_comm += 1
            else: n_amb_comm += 1

            by_c[iso] = {
                "draw_wise_env": [round(p_draw_lo, 4), round(p_draw_hi, 4)],
                "p_common_a0": round(p_a0, 4),
                "p_common_a1": round(p_a1, 4),
                "sharp_common_bounds": [round(p_comm_lo, 4), round(p_comm_hi, 4)],
                "gap_lo": round(abs(p_comm_lo - p_draw_lo), 6),
                "gap_hi": round(abs(p_draw_hi - p_comm_hi), 6),
                "witness_lo": witness_lo,
                "witness_hi": witness_hi,
                "exact_endpoint_sharpness": bool(sharp_lo and sharp_hi and witness_lo.startswith("a==") and witness_hi.startswith("a==")),
            }

        return {
            "params": {"half_life_yr": hl_yr, "slope_mult": slope_mult, "floor_mult": floor_mult, "rho_max": rho_max, "smooth_cap": smooth_cap},
            "counts_draw_wise_alpha80": {"pos": n_pos_draw, "ambig": n_amb_draw, "neg": n_neg_draw},
            "counts_common_rule_alpha80": {"pos": n_pos_comm, "ambig": n_amb_comm, "neg": n_neg_comm},
            "n_countries_endpoint_sharp_lo": n_sharp_lo_endpoint,
            "n_countries_endpoint_sharp_hi": n_sharp_hi_endpoint,
            "n_countries_strictly_conservative": n_strictly_conservative,
            "max_gap_across_16": round(max(max(v["gap_lo"], v["gap_hi"]) for v in by_c.values()), 6),
            "by_country": by_c,
        }

    baseline_sharp = _eval_config(hl_yr=5.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.82, smooth_cap=None)

    # Sensitivity sweep over half-life, slope cap, persistence rho_max, and smoothness restriction
    sensitivity_grid = {}
    for snm, kwargs in [
        ("hl_3yr_fast", dict(hl_yr=3.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.82)),
        ("hl_5yr_baseline", dict(hl_yr=5.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.82)),
        ("hl_10yr_slow", dict(hl_yr=10.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.82)),
        ("hl_20yr_very_slow", dict(hl_yr=20.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.82)),
        ("slope_tight_002", dict(hl_yr=5.0, slope_mult=0.25, floor_mult=0.02, rho_max=0.82)),
        ("slope_wide_010", dict(hl_yr=5.0, slope_mult=1.0, floor_mult=0.10, rho_max=0.82)),
        ("rho_070_less_pers", dict(hl_yr=5.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.70)),
        ("rho_090_more_pers", dict(hl_yr=5.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.90)),
        ("smooth_5pct_per_yr", dict(hl_yr=5.0, slope_mult=0.5, floor_mult=0.05, rho_max=0.82, smooth_cap=0.05)),
    ]:
        r = _eval_config(**kwargs)
        sensitivity_grid[snm] = {
            "params": r["params"],
            "counts_alpha80": r["counts_common_rule_alpha80"],
            "max_gap": r["max_gap_across_16"],
            "AUS_bounds": r["by_country"]["AUS"]["sharp_common_bounds"],
            "USA_bounds": r["by_country"]["USA"]["sharp_common_bounds"],
            "FRA_bounds": r["by_country"]["FRA"]["sharp_common_bounds"],
            "BEL_bounds": r["by_country"]["BEL"]["sharp_common_bounds"],
        }

    # Priority 6: Fiscal-Score Single-Peakedness Audit across ALL 1,200 draws x 16 countries!
    # Check whether R_30(tau) is strictly quasiconcave (at most 1 sign change in dR/dtau from + to -)
    # on tau in [5%, 80%] (151 grid points), so SFR_30(tau_2023) > 0 <=> tau_2023 < tau*_30!
    tau_grid = np.linspace(0.05, 0.80, 151)
    n_total_curves = 0
    n_single_peaked = 0
    n_sign_matches_peak_side = 0
    for ci, iso in enumerate(countries):
        ac = alpha_c[ci]
        tc = float(tau_2023[ci])
        kc = -s_i[:, ci:ci + 1] * (fac30[:, :, 1] + ac * fac30[:, :, 0] + (1.0 - ac) * (fac30[:, :, 2] + fac30[:, :, 3])) / 100.0
        for di in range(D):
            g_d = float(gamma[di])
            k_d = kc[di]
            dphi_g = 100.0 * ((tau_grid - tau0) + 0.5 * g_d * (tau_grid ** 2 - tau0 ** 2)) / (1.0 + g_d * tau0)
            # R_30(tau) = tau * sum_t disc30_t * exp(-dphi_g * k_d)
            ex = np.exp(np.clip(-dphi_g[:, None] * k_d[None, :], -40.0, 40.0))
            R_g = tau_grid * (ex @ disc30)
            dR = np.diff(R_g)
            # Count transitions from negative slope to positive slope (which violate single-peakedness!)
            n_neg_to_pos = int(np.sum((dR[:-1] < -1e-12) & (dR[1:] > 1e-12)))
            n_total_curves += 1
            if n_neg_to_pos == 0:
                n_single_peaked += 1
            tau_star = float(tau_grid[int(np.argmax(R_g))])
            # Local SFR at tc (using exact d(Phi_tilde)/dtau with 100x pp scaling!)
            dphi_c = 100.0 * ((tc - tau0) + 0.5 * g_d * (tc ** 2 - tau0 ** 2)) / (1.0 + g_d * tau0)
            dphi_p = 100.0 * (1.0 + g_d * tc) / (1.0 + g_d * tau0)
            lw = np.log(disc30) - dphi_c * k_d
            lw -= np.max(lw)
            wt = np.exp(lw); wt /= np.sum(wt)
            sfr_c = 1.0 - tc * dphi_p * float(wt @ k_d)
            if (sfr_c > 0 and tc < tau_star + 0.005) or (sfr_c <= 0 and tc >= tau_star - 0.005):
                n_sign_matches_peak_side += 1

    single_peaked_audit = {
        "n_country_draw_curves": int(n_total_curves),
        "frac_strictly_single_peaked": round(n_single_peaked / max(n_total_curves, 1), 6),
        "frac_local_SFR_sign_equals_peak_side": round(n_sign_matches_peak_side / max(n_total_curves, 1), 6),
    }

    return {
        "baseline_sharpness_witness": baseline_sharp,
        "continuation_sensitivity_grid": sensitivity_grid,
        "single_peakedness_audit": single_peaked_audit,
    }


def run_priority3_and_5(repo_root: Path) -> dict[str, Any]:
    proc_dir = repo_root / "data" / "processed"
    res_dir = repo_root / "results"
    core16 = prepare_lp_controls(pd.read_csv(proc_dir / "causal_panel_16.csv"))
    draws = dict(np.load(res_dir / "primary_posterior_draws.npz"))

    p3_emp = run_priority3_empirical_projection(core16)
    p3_mc = run_priority3_monte_carlo_benchmark()
    p3_mc500 = run_priority3c_500rep_informativeness_benchmark()
    p5 = run_priority5_common_continuation_sharpness(core16, draws)

    out = {
        "priority3a_empirical_projection": p3_emp,
        "priority3b_monte_carlo_benchmark": p3_mc,
        "priority3c_500rep_informativeness": p3_mc500,
        "priority5_common_continuation_sharpness": p5,
    }
    res_path = res_dir / "jpube_final_partial_id.json"
    res_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved Priority 3 & 5 results to {res_path}")
    return out
