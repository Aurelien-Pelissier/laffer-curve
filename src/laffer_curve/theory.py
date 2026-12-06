"""Analytical theory for memory-dependent dynamic fiscal capacity and Laffer surfaces.

Provides exact evaluations and numerical verifications for:
  - Proposition 1: First-order optimality condition for tau*_T under general
    convex distortion Phi(tau), discrete Volterra/exponential memory kernel
    K_tau(t), and decoupled endogenous-revenue budget feedback.
  - Corollary 1: Monotone comparative statics of tau*_T in horizon T via strict
    decreasing/increasing differences (Topkis 1978; Milgrom & Shannon 1994),
    requiring NO unverified unique-zero-crossing assumption.
  - Proposition 2: Pure memory-decay reversal witness (identical Y_0, tau_0,
    impact elasticity c_0, delayed drag amplitude c_1, and zero trend c_2 = 0,
    varying ONLY the geometric memory decay rate rho).
  - Proposition 3: Legislated-instrument multi-vector dynamic optimality for
    R_T(u) = sum_{t=0}^T beta^t tau_t(u) Y_t(u), where realized tax-to-GDP
    tau_t(u) is an endogenous output rather than a direct control variable.
  - Proposition 4: Ordering of dynamic revenue, output, debt-sustainability,
    and social-welfare optima, including explicit conditions under which
    tau^welf < tau^rev (and when Pigouvian/redistributive terms can invert it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import brentq

DistortionKind = Literal["linear", "quadratic", "wedge"]


def distortion_phi(tau: np.ndarray | float, kind: DistortionKind = "linear", gamma: float = 0.0) -> np.ndarray | float:
    """Evaluate distortion potential Phi(tau) anchored at Phi(0) = 0."""
    if kind == "linear":
        return tau
    if kind == "quadratic":
        return tau + 0.5 * gamma * (tau ** 2)
    if kind == "wedge":
        return -np.log(np.clip(1.0 - tau, 1e-9, None))
    raise ValueError(f"Unknown distortion kind: {kind}")


def distortion_dphi(tau: np.ndarray | float, kind: DistortionKind = "linear", gamma: float = 0.0) -> np.ndarray | float:
    """Evaluate marginal distortion Phi'(tau) > 0."""
    if kind == "linear":
        return np.ones_like(tau, dtype=float) if isinstance(tau, np.ndarray) else 1.0
    if kind == "quadratic":
        return 1.0 + gamma * tau
    if kind == "wedge":
        return 1.0 / np.clip(1.0 - tau, 1e-9, None)
    raise ValueError(f"Unknown distortion kind: {kind}")


def exponential_memory_kernel(
    T: int,
    impact: float,
    memory_weight: float,
    rho: float,
    growth_slope: float = 0.0,
) -> np.ndarray:
    """Cumulative log-output semi-elasticity K(t) for t = 0, ..., T.

    Combines:
      - instantaneous level elasticity ``impact``
      - exponentially accumulating geometric memory ``memory_weight * (1 - rho^t)``
      - persistent endogenous-growth drift ``growth_slope * t``
    """
    t = np.arange(T + 1, dtype=float)
    return impact + memory_weight * (1.0 - (rho ** t)) + growth_slope * t


def cumulative_pv_revenue(
    tau: np.ndarray | float,
    k_tau: np.ndarray,
    k_g: np.ndarray,
    *,
    phi_g: float = 0.0,
    beta: float = 0.96,
    g0: float = 0.015,
    kind: DistortionKind = "linear",
    gamma: float = 0.0,
    tau_ref: float = 0.0,
) -> np.ndarray:
    """Evaluate discounted present-value revenue R_T(tau) = sum_{t=0}^T beta^t tau Y_t(tau)."""
    tau_arr = np.atleast_1d(np.asarray(tau, dtype=float))
    T = len(k_tau) - 1
    t = np.arange(T + 1, dtype=float)
    disc = (beta * np.exp(g0)) ** t  # (T+1,)
    m_net = k_tau - phi_g * k_g      # (T+1,)
    dphi_val = distortion_phi(tau_arr, kind=kind, gamma=gamma) - distortion_phi(tau_ref, kind=kind, gamma=gamma)
    log_y = -np.outer(dphi_val, m_net)  # (n_tau, T+1)
    # Clip extreme exponents to avoid numerical overflow far off the peak
    log_y = np.clip(log_y, -50.0, 50.0)
    rev = tau_arr * (np.exp(log_y) @ disc)
    return rev


def revenue_weighted_distortion(
    tau: float,
    k_tau: np.ndarray,
    k_g: np.ndarray,
    *,
    phi_g: float = 0.0,
    beta: float = 0.96,
    g0: float = 0.015,
    kind: DistortionKind = "linear",
    gamma: float = 0.0,
    tau_ref: float = 0.0,
) -> float:
    """Revenue-weighted average cumulative net distortion M_bar_T(tau; phi_G)."""
    T = len(k_tau) - 1
    t = np.arange(T + 1, dtype=float)
    disc = (beta * np.exp(g0)) ** t
    m_net = k_tau - phi_g * k_g
    dphi_val = float(distortion_phi(tau, kind=kind, gamma=gamma) - distortion_phi(tau_ref, kind=kind, gamma=gamma))
    log_w = np.log(disc) - dphi_val * m_net
    log_w -= np.max(log_w)
    w = np.exp(log_w)
    w /= np.sum(w)
    return float(np.dot(w, m_net))


def dynamic_sfr(
    tau: float,
    k_tau: np.ndarray,
    k_g: np.ndarray,
    *,
    phi_g: float = 0.0,
    beta: float = 0.96,
    g0: float = 0.015,
    kind: DistortionKind = "linear",
    gamma: float = 0.0,
    tau_ref: float = 0.0,
) -> float:
    """Dynamic self-financing ratio dR_T/dtau divided by mechanical base sum beta^t Y_t.

    SFR = 1 - tau * Phi'(tau) * M_bar_T(tau; phi_G).
    Positive SFR => left side of the horizon-T Laffer curve (tax hike raises PV revenue).
    Negative SFR => right side (tax hike lowers PV revenue; tax cut self-finances >100%).
    """
    m_bar = revenue_weighted_distortion(
        tau, k_tau, k_g, phi_g=phi_g, beta=beta, g0=g0, kind=kind, gamma=gamma, tau_ref=tau_ref
    )
    return float(1.0 - tau * float(distortion_dphi(tau, kind=kind, gamma=gamma)) * m_bar)


def solve_optimal_tau(
    k_tau: np.ndarray,
    k_g: np.ndarray,
    *,
    phi_g: float = 0.0,
    beta: float = 0.96,
    g0: float = 0.015,
    kind: DistortionKind = "linear",
    gamma: float = 0.0,
    tau_ref: float = 0.0,
    tau_bounds: tuple[float, float] = (1e-4, 0.95),
) -> tuple[float, bool]:
    """Solve Proposition 1 FOC: 1 - tau * Phi'(tau) * M_bar_T(tau; phi_G) = 0.

    Returns ``(tau_star, is_interior)``. If SFR remains positive at the upper
    bound (e.g., M_net <= 0 everywhere), returns ``(tau_bounds[1], False)``.
    """
    lo, hi = tau_bounds
    f = lambda x: dynamic_sfr(
        x, k_tau, k_g, phi_g=phi_g, beta=beta, g0=g0, kind=kind, gamma=gamma, tau_ref=tau_ref
    )
    flo, fhi = f(lo), f(hi)
    if flo <= 0.0:
        return lo, False
    if fhi >= 0.0:
        return hi, False
    star = float(brentq(f, lo, hi, xtol=1e-11, rtol=1e-11, maxiter=200))
    return star, True


def critical_phi_g_horizon_invariant(k_tau: np.ndarray, k_g: np.ndarray) -> float | None:
    """Compute critical productive spending share where cumulative net drag is flat.

    For endpoint-matched invariance M_net(T) = M_net(0), returns
    (K_tau(T) - K_tau(0)) / (K_G(T) - K_G(0)) when denominator != 0.
    """
    dk_g = float(k_g[-1] - k_g[0])
    if abs(dk_g) < 1e-12:
        return None
    return float((k_tau[-1] - k_tau[0]) / dk_g)


def rate_decay_memory_kernel(
    T: int,
    impact: float,
    drag_amp: float,
    rho: float,
) -> np.ndarray:
    """Cumulative log-output semi-elasticity from a pure geometric growth-drag memory state.

    When delta log Y_t = -impact * delta Phi_t - drag_amp * m_{t-1} with
    m_t = rho * m_{t-1} + delta Phi_t (zero permanent growth drift c_2 = 0),
    a unit permanent step in Phi at t = 0 produces:
        K(0) = impact,
        K(t) = impact + drag_amp * sum_{s=1}^t rho^{s-1}
             = impact + drag_amp * (1 - rho^t) / (1 - rho)   for t >= 1.
    Varying ONLY rho isolates memory persistence while keeping impact c_0,
    delayed drag amplitude c_1, and zero trend c_2 = 0 strictly identical.
    """
    t = np.arange(T + 1, dtype=float)
    if abs(1.0 - rho) < 1e-12:
        return impact + drag_amp * t
    return impact + drag_amp * (1.0 - (rho ** t)) / (1.0 - rho)


def check_log_rev_single_crossing(
    tau_grid: np.ndarray,
    k_tau: np.ndarray,
    k_g: np.ndarray,
    *,
    phi_g: float = 0.0,
    beta: float = 0.96,
    g0: float = 0.015,
    kind: DistortionKind = "wedge",
    gamma: float = 0.0,
    tau_ref: float = 0.0,
) -> np.ndarray:
    """Compute d/dtau log R_{T+1}(tau) - d/dtau log R_T(tau) across tau_grid.

    By exact identity:
      d/dtau log R_{T+1}(tau) - d/dtau log R_T(tau)
        = -Phi'(tau) * w_{T+1,T+1}(tau) * [M_net(T+1) - M_bar_T(tau)].
    Strictly negative for ALL tau in (0, 1) whenever M_net(t) is strictly
    increasing, establishing strict decreasing differences (Milgrom & Shannon 1994).
    """
    T = len(k_tau) - 2
    assert T >= 0
    m_net_next = float(k_tau[T + 1] - phi_g * k_g[T + 1])
    diffs = np.zeros_like(tau_grid, dtype=float)
    t_all = np.arange(T + 2, dtype=float)
    disc_all = (beta * np.exp(g0)) ** t_all
    m_all = k_tau - phi_g * k_g
    for i, tv in enumerate(tau_grid):
        dphi_v = float(distortion_phi(float(tv), kind=kind, gamma=gamma) - distortion_phi(tau_ref, kind=kind, gamma=gamma))
        log_w = np.log(disc_all) - dphi_v * m_all
        log_w -= np.max(log_w)
        w = np.exp(log_w)
        w /= np.sum(w)
        m_bar_T = float(np.dot(w[: T + 1] / np.sum(w[: T + 1]), m_all[: T + 1]))
        dp = float(distortion_dphi(float(tv), kind=kind, gamma=gamma))
        diffs[i] = -dp * float(w[T + 1]) * (m_net_next - m_bar_T)
    return diffs


def endogenous_public_capital_path(
    tau: float,
    tau0: float,
    k_tau: np.ndarray,
    *,
    phi_inv: float = 0.074,
    phi_cons: float = 0.0,
    phi_trans: float = 0.0,
    k_cons: np.ndarray | None = None,
    k_trans: np.ndarray | None = None,
    inv0_share: float = 0.033,
    delta_g: float = 0.05,
    eta_g: float = 0.065,
    g0: float = 0.015,
    kind: DistortionKind = "wedge",
    gamma: float = 0.0,
    n_iter: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve coupled output Y_t, tax receipts R_t, and public capital K^G_t paths.

    Decouples productive public expenditure from the tax distortion potential Phi(tau):
    marginal spending is funded out of REALIZED marginal tax revenue Delta R_t = R_t - R_{t,0},
    and public investment accumulates a separate public capital stock K^G_{t+1} = (1-delta_G) K^G_t + I^G_t
    entering log output with concave diminishing returns eta_G * log(K^G_t / K^G_{t,0}).
    """
    T = len(k_tau) - 1
    t_arr = np.arange(T + 1, dtype=float)
    y0_path = np.exp(g0 * t_arr)
    r0_path = tau0 * y0_path
    # Exact discrete-time balanced-growth public capital: K_t = (1-delta_g) K_{t-1} + I_t
    # => K_0 * exp(g0) = (1 - delta_g) K_0 + inv0_share * exp(g0)
    eg = float(np.exp(g0))
    kg0_init = inv0_share * eg / max(eg - 1.0 + delta_g, 1e-4)
    kg0_path = kg0_init * y0_path
    ig0_path = inv0_share * y0_path

    dphi = float(distortion_phi(tau, kind=kind, gamma=gamma) - distortion_phi(tau0, kind=kind, gamma=gamma))
    tax_drag = dphi * k_tau  # positive = log output loss

    kc = np.zeros(T + 1) if k_cons is None else k_cons
    kt = np.zeros(T + 1) if k_trans is None else k_trans

    y_path = y0_path * np.exp(np.clip(-tax_drag, -4.0, 4.0))
    kg_path = kg0_path.copy()
    for _ in range(n_iter):
        r_path = tau * y_path
        dr_path = r_path - r0_path  # realized marginal revenue
        # Accumulate public capital stock (floored at 20% of baseline investment)
        kg_new = np.zeros(T + 1)
        kg_prev = kg0_init
        for t in range(T + 1):
            ig_t = max(ig0_path[t] + phi_inv * dr_path[t], 0.10 * ig0_path[t])
            kg_cur = (1.0 - delta_g) * kg_prev + ig_t if t > 0 else kg0_init + (ig_t - ig0_path[0])
            kg_cur = max(kg_cur, 0.15 * kg0_path[t])
            kg_new[t] = kg_cur
            kg_prev = kg_cur
        # Separate current-spending feedback scaled by realized marginal revenue share of Y_{t,0}
        dr_share = np.clip(dr_path / np.maximum(y0_path, 1e-9), -0.5, 0.5)
        log_gain_kg = eta_g * np.log(kg_new / np.maximum(kg0_path, 1e-12))
        log_gain_cur = phi_cons * dr_share * kc + phi_trans * dr_share * kt
        log_y_dev = np.clip(-tax_drag + log_gain_kg + log_gain_cur, -4.0, 4.0)
        y_new = y0_path * np.exp(log_y_dev)
        if np.max(np.abs(y_new - y_path) / np.maximum(y0_path, 1e-9)) < 1e-7:
            y_path, kg_path = y_new, kg_new
            break
        y_path = 0.5 * y_path + 0.5 * y_new
        kg_path = kg_new
    return y_path, tau * y_path, kg_path


@dataclass(frozen=True)
class MemoryWitnessResult:
    """Two economies with identical Y_0, tau_0, c_0, c_1, and c_2=0, differing ONLY in rho."""

    horizons: list[int]
    tau_star_fast: list[float]
    tau_star_slow: list[float]
    sfr_at_tau0_fast: list[float]
    sfr_at_tau0_slow: list[float]
    tau0: float
    impact: float
    drag_amp: float
    rho_fast: float
    rho_slow: float


def memory_reversal_witness(
    tau0: float = 0.42,
    impact: float = 0.80,
    drag_amp: float = 0.25,
    rho_fast: float = 0.35,
    rho_slow: float = 0.84,
    horizons: tuple[int, ...] = (0, 1, 5, 10, 20, 30),
    beta: float = 0.96,
    g0: float = 0.015,
) -> MemoryWitnessResult:
    """Pure memory-decay reversal witness (Proposition 2).

    Both economies share IDENTICAL initial output Y_0, initial tax burden tau_0 = 42%,
    instantaneous impact elasticity c_0 = 0.80, delayed growth-drag amplitude c_1 = 0.25,
    and zero permanent growth trend c_2 = 0. They differ SOLELY in the geometric decay
    rate rho of the fiscal memory state (rho = 0.35 vs rho = 0.84).

    At T = 0 both have K(0) = c_0 = 0.80, static peak tau*_0 = 5/9 = 55.56%, and
    SFR_0(0.42) = +0.421. At T = 30, fast decay keeps tau*_30 > 0.42 (SFR > 0), while
    slow decay pushes tau*_30 < 0.42 (SFR < 0).
    """
    max_t = max(horizons)
    k_fast = rate_decay_memory_kernel(max_t, impact=impact, drag_amp=drag_amp, rho=rho_fast)
    k_slow = rate_decay_memory_kernel(max_t, impact=impact, drag_amp=drag_amp, rho=rho_slow)
    k_zero = np.zeros(max_t + 1)

    ts_f, ts_s, sfr_f, sfr_s = [], [], [], []
    for H in horizons:
        tf, _ = solve_optimal_tau(k_fast[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge")
        ts, _ = solve_optimal_tau(k_slow[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge")
        ts_f.append(tf)
        ts_s.append(ts)
        sfr_f.append(dynamic_sfr(tau0, k_fast[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge"))
        sfr_s.append(dynamic_sfr(tau0, k_slow[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge"))
    return MemoryWitnessResult(
        horizons=list(horizons),
        tau_star_fast=ts_f,
        tau_star_slow=ts_s,
        sfr_at_tau0_fast=sfr_f,
        sfr_at_tau0_slow=sfr_s,
        tau0=tau0,
        impact=impact,
        drag_amp=drag_amp,
        rho_fast=rho_fast,
        rho_slow=rho_slow,
    )
