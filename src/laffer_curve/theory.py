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
    has_cur = (abs(phi_cons) > 1e-12) or (abs(phi_trans) > 1e-12)
    if abs(phi_inv) <= 1e-12 and not has_cur:
        return y_path, tau * y_path, kg_path

    # Exact causal period-by-period fixed-point solve (each period t depends only on kg_{t-1} and y_t!)
    if not has_cur and n_iter >= 20:
        kg_prev = kg0_init
        for t in range(T + 1):
            y_bar = y0_path[t] * float(np.exp(np.clip(-tax_drag[t], -4.0, 4.0)))
            ig_floor = 0.10 * ig0_path[t]
            kg_floor = 0.15 * kg0_path[t]
            base_k = (kg0_init - ig0_path[0]) if t == 0 else ((1.0 - delta_g) * kg_prev)

            def _resid(u: float) -> float:
                yt = float(np.exp(u))
                ig_t = max(ig0_path[t] + phi_inv * (tau * yt - r0_path[t]), ig_floor)
                kg_t = max(base_k + ig_t, kg_floor)
                return u - (float(np.log(max(y_bar, 1e-30))) + eta_g * float(np.log(kg_t / kg0_path[t])))

            u_lo = float(np.log(max(y_bar, 1e-30))) - 4.0
            u_hi = float(np.log(max(y_bar, 1e-30))) + 4.0
            if _resid(u_lo) <= 0.0 <= _resid(u_hi):
                u_star = float(brentq(_resid, u_lo, u_hi, xtol=1e-13, rtol=1e-13, maxiter=200))
            else:
                u_star = float(np.log(max(y_bar, 1e-30)))
            yt = float(np.exp(u_star))
            ig_t = max(ig0_path[t] + phi_inv * (tau * yt - r0_path[t]), ig_floor)
            kg_cur = max(base_k + ig_t, kg_floor)
            y_path[t] = yt
            kg_path[t] = kg_cur
            kg_prev = kg_cur
        return y_path, tau * y_path, kg_path

    for _ in range(n_iter):
        r_path = tau * y_path
        dr_path = r_path - r0_path  # realized marginal revenue
        # Accumulate public capital stock (floored at 10% of baseline investment)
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


def unit_area_memory_kernel(
    T: int,
    impact: float,
    total_delayed_drag: float,
    rho: float,
) -> np.ndarray:
    """Cumulative log-output semi-elasticity under the EMPIRICAL unit-area normalization.

    Matches the exact state-space filter used in ``bayesian_model.py``:
      m_t = rho * m_{t-1} + (1 - rho) * delta Phi_t,   m_{-1} = 0,
      delta log Y_t = -impact * delta Phi_t - total_delayed_drag * m_{t-1}.
    For a unit permanent step at t = 0, sum_{t=0}^infty m_t = 1 strictly for ALL rho in [0, 1),
    and the cumulative kernel is:
      K(0) = impact,
      K(t) = impact + total_delayed_drag * (1 - rho^t)   for t >= 1,
    so BOTH the static impact K(0) = impact AND the asymptotic steady-state loss
    K(infty) = impact + total_delayed_drag are STRICTLY IDENTICAL across rho!
    Varying rho isolates pure temporal redistribution (front-loaded vs. back-loaded drag).
    """
    t = np.arange(T + 1, dtype=float)
    return impact + total_delayed_drag * (1.0 - (rho ** t))


def unit_area_memory_reversal_witness(
    tau0: float = 0.38,
    impact: float = 0.80,
    total_delayed_drag: float = 2.00,
    rho_front: float = 0.25,
    rho_back: float = 0.88,
    horizons: tuple[int, ...] = (0, 1, 3, 5, 10, 20, 30, 50, 100),
    beta: float = 0.96,
    g0: float = 0.015,
) -> dict[str, object]:
    """Proposition 3: Pure timing memory reversal under empirical unit-area normalization.

    Two economies have IDENTICAL:
      - initial state (Y_0, tau_0 = 38%),
      - static annual optimum tau*_0 = 1 / (1 + c_0) = 55.56% (SFR_0 > 0),
      - cumulative impulse area sum_{t=0}^infty m_t = 1,
      - limiting output loss K_infty = c_0 + c_1 = 2.80,
      - limiting ANNUAL optimum tau*_{ann,infty} = 1 / (1 + c_0 + c_1) = 26.32%,
    differing SOLELY in the temporal distribution parameter rho (0.25 front-loaded vs. 0.88 back-loaded).

    IMPORTANT DISTINCTION (infinite-horizon discounted vs. limiting annual optimum):
    Even though both economies share the EXACT same limiting annual Laffer curve and peak (26.32%),
    their infinite-horizon DISCOUNTED cumulative revenue optima argmax_tau sum_{t=0}^infty beta^t tau Y_t(tau)
    remain STRICTLY DISTINCT whenever beta * exp(g_0) < 1 (front-loaded 26.68% vs. back-loaded 28.74%),
    because transitional trajectories enter the discounted sum with positive weight.
    At intermediate horizons (e.g. T = 10), front-loaded drag yields SFR_10 < 0 (right of peak)
    while back-loaded drag yields SFR_10 > 0 (left of peak), reversing the policy sign purely via timing.
    """
    max_t = max(horizons)
    k_front = unit_area_memory_kernel(max_t, impact, total_delayed_drag, rho_front)
    k_back = unit_area_memory_kernel(max_t, impact, total_delayed_drag, rho_back)
    k_zero = np.zeros(max_t + 1)

    # Default anchoring tau_ref = tau0 matches manuscript eq. (1): log Y_t(tau) = log Y_{t,0} - [Phi(tau)-Phi(tau0)] K(t).
    # We also report unanchored (tau_ref = 0) values side by side for complete transparency.
    ts_f, ts_b, sfr_f, sfr_b = [], [], [], []
    ts_f_u, ts_b_u, sfr_f_u, sfr_b_u = [], [], [], []
    for H in horizons:
        tf, _ = solve_optimal_tau(k_front[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=tau0)
        tb, _ = solve_optimal_tau(k_back[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=tau0)
        ts_f.append(float(tf))
        ts_b.append(float(tb))
        sfr_f.append(float(dynamic_sfr(tau0, k_front[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=tau0)))
        sfr_b.append(float(dynamic_sfr(tau0, k_back[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=tau0)))
        tfu, _ = solve_optimal_tau(k_front[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=0.0)
        tbu, _ = solve_optimal_tau(k_back[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=0.0)
        ts_f_u.append(float(tfu))
        ts_b_u.append(float(tbu))
        sfr_f_u.append(float(dynamic_sfr(tau0, k_front[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=0.0)))
        sfr_b_u.append(float(dynamic_sfr(tau0, k_back[: H + 1], k_zero[: H + 1], beta=beta, g0=g0, kind="wedge", tau_ref=0.0)))

    # Infinite-horizon DISCOUNTED cumulative optimum (T_inf large enough that (beta*exp(g0))^T_inf < 1e-16)
    r_disc = beta * float(np.exp(g0))
    t_inf = int(np.ceil(np.log(1e-16) / np.log(r_disc))) if r_disc < 1.0 else 5000
    t_inf = max(t_inf, 2000)
    kf_inf = unit_area_memory_kernel(t_inf, impact, total_delayed_drag, rho_front)
    kb_inf = unit_area_memory_kernel(t_inf, impact, total_delayed_drag, rho_back)
    kz_inf = np.zeros(t_inf + 1)
    tau_disc_inf_front, _ = solve_optimal_tau(kf_inf, kz_inf, beta=beta, g0=g0, kind="wedge", tau_ref=tau0)
    tau_disc_inf_back, _ = solve_optimal_tau(kb_inf, kz_inf, beta=beta, g0=g0, kind="wedge", tau_ref=tau0)
    sfr_disc_inf_front = float(dynamic_sfr(tau0, kf_inf, kz_inf, beta=beta, g0=g0, kind="wedge", tau_ref=tau0))
    sfr_disc_inf_back = float(dynamic_sfr(tau0, kb_inf, kz_inf, beta=beta, g0=g0, kind="wedge", tau_ref=tau0))
    tau_disc_inf_front_u, _ = solve_optimal_tau(kf_inf, kz_inf, beta=beta, g0=g0, kind="wedge", tau_ref=0.0)
    tau_disc_inf_back_u, _ = solve_optimal_tau(kb_inf, kz_inf, beta=beta, g0=g0, kind="wedge", tau_ref=0.0)

    return {
        "normalization": "unit_area_m_t = rho*m_{t-1} + (1-rho)*dPhi_t",
        "tau_ref_anchoring": float(tau0),
        "tau0": float(tau0),
        "impact": float(impact),
        "total_delayed_drag": float(total_delayed_drag),
        "beta": float(beta),
        "g0": float(g0),
        "k_infty_both": float(impact + total_delayed_drag),
        "tau_star_static_both": float(1.0 / (1.0 + impact)),
        "tau_star_limiting_annual_both": float(1.0 / (1.0 + impact + total_delayed_drag)),
        "tau_star_asymp_both": float(1.0 / (1.0 + impact + total_delayed_drag)),
        "tau_star_discounted_infty_front": float(tau_disc_inf_front),
        "tau_star_discounted_infty_back": float(tau_disc_inf_back),
        "tau_star_discounted_infty_gap_pp": float(100.0 * (tau_disc_inf_back - tau_disc_inf_front)),
        "sfr_discounted_infty_front": sfr_disc_inf_front,
        "sfr_discounted_infty_back": sfr_disc_inf_back,
        "unanchored_tau_ref_0": {
            "tau_star_front": ts_f_u,
            "tau_star_back": ts_b_u,
            "sfr_front": sfr_f_u,
            "sfr_back": sfr_b_u,
            "tau_star_discounted_infty_front": float(tau_disc_inf_front_u),
            "tau_star_discounted_infty_back": float(tau_disc_inf_back_u),
            "tau_star_discounted_infty_gap_pp": float(100.0 * (tau_disc_inf_back_u - tau_disc_inf_front_u)),
        },
        "t_inf_truncation": int(t_inf),
        "truncation_tail_weight": float(r_disc ** t_inf),
        "rho_front": float(rho_front),
        "rho_back": float(rho_back),
        "horizons": [int(h) for h in horizons],
        "tau_star_front": ts_f,
        "tau_star_back": ts_b,
        "sfr_front": sfr_f,
        "sfr_back": sfr_b,
        "delayed_shift_10_to_50_front_pp": float(100.0 * (ts_f[horizons.index(50)] - ts_f[horizons.index(10)])) if (10 in horizons and 50 in horizons) else None,
        "delayed_shift_10_to_50_back_pp": float(100.0 * (ts_b[horizons.index(50)] - ts_b[horizons.index(10)])) if (10 in horizons and 50 in horizons) else None,
    }


def check_public_capital_contraction(
    tau_grid: np.ndarray,
    tau0: float,
    k_tau: np.ndarray,
    *,
    phi_inv: float = 1.0,
    inv0_share: float = 0.0324,
    delta_g: float = 0.05,
    eta_g: float = 0.164,
    g0: float = 0.015,
    kind: DistortionKind = "quadratic",
    gamma: float = 1.0,
) -> dict[str, object]:
    """Verify UNIFORM GLOBAL Banach contraction on an explicit compact invariant interval [K_min, K_max].

    For fixed period t and prior stock K^G_{t-1} > 0, the capital update operator is:
        F_t(K) = max(K_min,t, A_t + B_t * K^{eta_G}),
    where:
        base_k  = (K^G_0 - I^G_0) if t == 0 else (1 - delta_G) * K^G_{t-1},
        K_min,t = max(base_k + 0.10 * I^G_{t,0}, 0.15 * K^G_{t,0}) > 0,
        A_t     = base_k + I^G_{t,0} - phi_inv * R_{t,0},
        B_t     = phi_inv * tau * Y^0_t(tau) / (K^G_{t,0})^{eta_G} >= 0.

    By Young's inequality (eps = 1/2), K_max,t = max(K_min,t, 2*max(A_t,0) + 2*(1-eta_G)*(2^{eta_G}*B_t)^{1/(1-eta_G)})
    satisfies F_t([K_min,t, K_max,t]) subseteq [K_min,t, K_max,t].

    Because F_t'(K) = eta_G * B_t * K^{eta_G - 1} is strictly DECREASING in K above the kink
    K_kink = ((K_min,t - A_t)/B_t)^{1/eta_G} (and 0 below it), and max(K_min,t, .) is 1-Lipschitz:
      1. Uniform unsharpened Lipschitz bound: L_bar_t = eta_G * B_t * K_min,t^{eta_G - 1} (depends ONLY on K_min,t!).
      2. Exact uniform global Lipschitz bound on [K_min,t, K_max,t]:
             L_sup_t = eta_G * B_t * max(K_min,t, K_kink)^{eta_G - 1} <= L_bar_t.
      3. Independent non-negative intercept uniqueness (strict convexity of K - A_t - B_t K^{eta_G}):
             if A_t >= 0 and B_t > 0, the positive fixed point is unique even without L_bar_t < 1.

    Also verifies:
      - Where the investment floor binds (requiring external financing > 0 beyond incremental receipts),
      - The non-uniqueness counterexample F(x) = max(1, -10 + 8*sqrt(x)) (A < 0, L_sup > 1) having
        multiple positive fixed points despite a local derivative < 1 at its largest root.
    """
    max_L_local = 0.0
    max_L_uniform_kmin = 0.0
    max_L_uniform_exact = 0.0
    min_A_t = float("inf")
    n_neg_A = 0
    n_floor_bind = 0
    max_floor_gap_gdp = 0.0
    floor_bind_taus: list[float] = []
    invariance_holds = True
    max_resid = 0.0

    T = len(k_tau) - 1
    t_arr = np.arange(T + 1, dtype=float)
    y0_p = np.exp(g0 * t_arr)
    r0_p = tau0 * y0_p
    eg = float(np.exp(g0))
    kg0_init = inv0_share * eg / max(eg - 1.0 + delta_g, 1e-4)
    kg0_p = kg0_init * y0_p
    ig0_p = inv0_share * y0_p

    for tv in tau_grid:
        tau_f = float(tv)
        y_p, r_p, kg_p = endogenous_public_capital_path(
            tau_f, tau0, k_tau, phi_inv=phi_inv, inv0_share=inv0_share,
            delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=40,
        )
        dphi = float(distortion_phi(tau_f, kind=kind, gamma=gamma) - distortion_phi(tau0, kind=kind, gamma=gamma))
        y_bar_p = y0_p * np.exp(np.clip(-dphi * k_tau, -4.0, 4.0))

        # Local fixed-point derivative (for reference alongside global uniform bounds)
        L_loc = eta_g * phi_inv * r_p / np.maximum(kg_p, 1e-12)
        max_L_local = max(max_L_local, float(np.max(L_loc)))

        tau_binds = False
        kg_prev = kg0_init
        for t in range(T + 1):
            base_k = (kg0_init - ig0_p[0]) if t == 0 else ((1.0 - delta_g) * kg_prev)
            ig_floor = 0.10 * ig0_p[t]
            k_min = max(base_k + ig_floor, 0.15 * kg0_p[t])
            A_t = base_k + ig0_p[t] - phi_inv * r0_p[t]
            B_t = phi_inv * tau_f * y_bar_p[t] / (kg0_p[t] ** eta_g)
            min_A_t = min(min_A_t, float(A_t))
            if A_t < 0.0:
                n_neg_A += 1

            # Explicit compact invariant upper bound K_max,t via Young's inequality (eps = 0.5)
            if B_t > 0.0 and 0.0 < eta_g < 1.0:
                young_c = (1.0 - eta_g) * ((2.0 ** eta_g) * B_t) ** (1.0 / (1.0 - eta_g))
                k_max = max(k_min, 2.0 * max(A_t, 0.0) + 2.0 * young_c)
                L_kmin = eta_g * B_t * (k_min ** (eta_g - 1.0))
                if A_t + B_t * (k_min ** eta_g) < k_min:
                    k_kink = ((k_min - A_t) / B_t) ** (1.0 / eta_g)
                    L_exact = eta_g * B_t * (max(k_min, k_kink) ** (eta_g - 1.0))
                else:
                    L_exact = L_kmin
                # Verify self-mapping F_t(K_min) >= K_min and F_t(K_max) <= K_max
                f_hi = max(k_min, A_t + B_t * (k_max ** eta_g))
                if f_hi > k_max * (1.0 + 1e-12):
                    invariance_holds = False
            else:
                k_max = max(k_min, A_t)
                L_kmin = 0.0
                L_exact = 0.0

            max_L_uniform_kmin = max(max_L_uniform_kmin, float(L_kmin))
            max_L_uniform_exact = max(max_L_uniform_exact, float(L_exact))

            # Investment-floor external-financing audit
            ig_unfloored = ig0_p[t] + phi_inv * (r_p[t] - r0_p[t])
            if ig_unfloored < ig_floor - 1e-12:
                n_floor_bind += 1
                tau_binds = True
                max_floor_gap_gdp = max(max_floor_gap_gdp, float((ig_floor - ig_unfloored) / y0_p[t]))
            kg_prev = float(kg_p[t])

        if tau_binds:
            floor_bind_taus.append(round(100.0 * tau_f, 2))

        # Fixed-point residual
        y_chk = y0_p * np.exp(np.clip(-dphi * k_tau + eta_g * np.log(kg_p / kg0_p), -4.0, 4.0))
        max_resid = max(max_resid, float(np.max(np.abs(y_chk - y_p) / y0_p)))

    # Verify non-uniqueness counterexample F(x) = max(1, -10 + 8*sqrt(x)) (A = -10 < 0, L_kmin = 4 > 1)
    # Fixed points: x = 1 (floor), plus roots of sqrt(x)^2 - 8*sqrt(x) + 10 = 0 => sqrt(x) = 4 +/- sqrt(6)
    r_mid = float((4.0 - np.sqrt(6.0)) ** 2)
    r_hi = float((4.0 + np.sqrt(6.0)) ** 2)
    f_prime_hi = float(4.0 / np.sqrt(r_hi))  # < 1 locally!
    f_prime_kink = float(4.0 / (11.0 / 8.0))  # > 1 on domain!

    return {
        "max_lipschitz_L_uniform_kmin": max_L_uniform_kmin,
        "max_lipschitz_L_uniform_exact": max_L_uniform_exact,
        "max_lipschitz_L_local_fp": max_L_local,
        # Backwards-compatible alias pointing to the TRUE uniform exact global constant
        "max_lipschitz_L": max_L_uniform_exact,
        "is_global_uniform_contraction": bool(max_L_uniform_exact < 1.0 and invariance_holds),
        "is_strict_contraction": bool(max_L_uniform_exact < 1.0 and invariance_holds),
        "invariant_domain_verified": bool(invariance_holds),
        "min_intercept_A_t": min_A_t,
        "n_cells_negative_A_t": int(n_neg_A),
        "n_cells_total": int(len(tau_grid) * (T + 1)),
        "all_intercepts_nonnegative": bool(n_neg_A == 0),
        "n_cells_floor_binding": int(n_floor_bind),
        "floor_binding_tau_min_pct": min(floor_bind_taus) if floor_bind_taus else None,
        "floor_binding_tau_max_pct": max(floor_bind_taus) if floor_bind_taus else None,
        "max_floor_external_financing_pct_gdp": float(100.0 * max_floor_gap_gdp),
        "max_rel_fixed_point_residual": max_resid,
        "phi_inv": float(phi_inv),
        "eta_g": float(eta_g),
        "delta_g": float(delta_g),
        "inv0_share": float(inv0_share),
        "counterexample_nonunique": {
            "map": "F(x) = max(1, -10 + 8*sqrt(x))",
            "fixed_points": [1.0, round(r_mid, 6), round(r_hi, 6)],
            "local_deriv_at_largest_fp": round(f_prime_hi, 6),
            "uniform_deriv_at_kink": round(f_prime_kink, 6),
        },
    }


def dynamic_envelope_sensitivity_bound(
    tau0: float,
    k_tau: np.ndarray,
    *,
    phi_inv: float = 1.0,
    inv0_share: float = 0.0324,
    delta_g: float = 0.05,
    eta_g: float = 0.156,
    beta: float = 0.96,
    g0: float = 0.015,
    kind: DistortionKind = "quadratic",
    gamma: float = 1.0,
    eps: float = 1e-4,
) -> dict[str, float | bool]:
    """Verify Proposition 1b: Dynamic revenue-recycling sensitivity bound.

    Computes exact optimal peaks tau*_T(0) and tau*_T(phi), curvature lower bound
    m_T(phi) = min_{tau in [lo, hi]} (-d^2 R_T / dtau^2), the exact first-order score
    shift |dR_T/dtau(tau*_0, phi)|, its decomposition into:
      - the exact timing-covariance term sum_s beta^s * phi * (mu_{s,T} - mu_bar_T) * (dR_s/dtau),
      - the baseline-level weighting term Delta^lvl_T (arising because Delta R_t = R_t - R_{t,0} != 0
        at tau*_0 even when sum beta^t dR_t/dtau = 0!),
    and both the exact MVT bound B_mvt = |F(tau*_0, phi)| / m_T and the Cauchy-Schwarz
    structural bound B_cs(phi, K^G, K_tau) >= B_mvt >= |tau*_T(phi) - tau*_T(0)|.
    """
    T = len(k_tau) - 1
    disc = beta ** np.arange(T + 1, dtype=float)
    t_arr = np.arange(T + 1, dtype=float)
    y0_p = np.exp(g0 * t_arr)
    eg = float(np.exp(g0))
    kg0_init = inv0_share * eg / max(eg - 1.0 + delta_g, 1e-4)
    kg0_p = kg0_init * y0_p

    def _pv_rev(tv: float, pv: float) -> float:
        _, r_p, _ = endogenous_public_capital_path(
            tv, tau0, k_tau, phi_inv=pv, inv0_share=inv0_share,
            delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=60,
        )
        return float(np.dot(disc, r_p))

    def _drev(tv: float, pv: float) -> float:
        return (_pv_rev(tv + eps, pv) - _pv_rev(tv - eps, pv)) / (2.0 * eps)

    def _d2rev(tv: float, pv: float) -> float:
        return (_pv_rev(tv + eps, pv) - 2.0 * _pv_rev(tv, pv) + _pv_rev(tv - eps, pv)) / (eps ** 2)

    grid = np.linspace(0.05, 0.85, 321)
    r0_vals = np.array([_pv_rev(float(tv), 0.0) for tv in grid])
    rp_vals = np.array([_pv_rev(float(tv), phi_inv) for tv in grid])
    i0 = int(np.argmax(r0_vals))
    ip = int(np.argmax(rp_vals))
    # Refine interior peaks with brentq
    def _refine(idx: int, pv: float) -> float:
        lo_g = float(grid[max(idx - 2, 0)])
        hi_g = float(grid[min(idx + 2, len(grid) - 1)])
        flo, fhi = _drev(lo_g, pv), _drev(hi_g, pv)
        if flo > 0.0 and fhi < 0.0:
            return float(brentq(lambda x: _drev(x, pv), lo_g, hi_g, xtol=1e-9))
        return float(grid[idx])

    tau_star_0 = _refine(i0, 0.0)
    tau_star_p = _refine(ip, phi_inv)
    actual_shift = abs(tau_star_p - tau_star_0)

    # Curvature lower bound m_T on [min(tau_star_0, tau_star_p), max(tau_star_0, tau_star_p)]
    seg = np.linspace(min(tau_star_0, tau_star_p) - 0.002, max(tau_star_0, tau_star_p) + 0.002, 25)
    curvs = np.array([-_d2rev(float(x), phi_inv) for x in seg])
    m_T = float(np.min(curvs))

    # Evaluate exact score F(tau*_0, phi) and its Cauchy-Schwarz decomposition!
    F_at_0 = _drev(tau_star_0, phi_inv)
    y_p, r_p, kg_p = endogenous_public_capital_path(
        tau_star_0, tau0, k_tau, phi_inv=phi_inv, inv0_share=inv0_share,
        delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=60,
    )
    _, r_hi, _ = endogenous_public_capital_path(
        tau_star_0 + eps, tau0, k_tau, phi_inv=phi_inv, inv0_share=inv0_share,
        delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=60,
    )
    _, r_lo, _ = endogenous_public_capital_path(
        tau_star_0 - eps, tau0, k_tau, phi_inv=phi_inv, inv0_share=inv0_share,
        delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=60,
    )
    dr_dtau = (r_hi - r_lo) / (2.0 * eps)  # period-by-period marginal revenue dR_s/dtau

    # Dynamic multiplier weight mu_{s,T} = active_s * eta_G * sum_{t=s}^T beta^{t-s} (1-delta_G)^{t-s} (R_t / K^G_t)
    # (zero in any period where the 10% investment floor binds, so dI^G_s/dR_s = 0)
    ig0_p = inv0_share * y0_p
    r_base = tau0 * y0_p
    active_ig = (ig0_p + phi_inv * (r_p - r_base) > 0.10 * ig0_p).astype(float)
    mu_s = np.zeros(T + 1)
    rk_ratio = r_p / np.maximum(kg_p, 1e-12)
    for s in range(T + 1):
        dt = np.arange(T + 1 - s, dtype=float)
        mu_s[s] = active_ig[s] * eta_g * float(np.sum((beta * (1.0 - delta_g)) ** dt * rk_ratio[s:]))

    w_norm = disc / np.sum(disc)
    mu_bar = float(np.dot(w_norm, mu_s))
    # Direct fixed-K^G term sum beta^t [(K^G_t/K^G_{t,0})^eta_G - 1] * dR_t^(0)/dtau
    _, r0_hi, _ = endogenous_public_capital_path(tau_star_0 + eps, tau0, k_tau, phi_inv=0.0, inv0_share=inv0_share, delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=5)
    _, r0_lo, _ = endogenous_public_capital_path(tau_star_0 - eps, tau0, k_tau, phi_inv=0.0, inv0_share=inv0_share, delta_g=delta_g, eta_g=eta_g, g0=g0, kind=kind, gamma=gamma, n_iter=5)
    dr0_dtau = (r0_hi - r0_lo) / (2.0 * eps)
    kg_fac = (kg_p / kg0_p) ** eta_g - 1.0
    delta_lvl = float(np.dot(disc, kg_fac * dr0_dtau))

    # Timing covariance term: phi * sum_s beta^s * (mu_s - mu_bar) * dr_dtau_s
    # Note: sum_s beta^s * mu_bar * dr_dtau_s = mu_bar * F_at_0!
    # Rearranging exact identity F = delta_lvl + phi * sum_s beta^s mu_s dr_dtau_s:
    #   (1 - phi * mu_bar) * F = delta_lvl + phi * sum_s beta^s (mu_s - mu_bar) dr_dtau_s
    # Wait: even cleaner without inverting (1 - phi*mu_bar), since sum beta^s dr0_dtau_s = 0:
    cov_exact = float(phi_inv * np.dot(disc, (mu_s - mu_bar) * dr_dtau))
    # Cauchy-Schwarz upper bound on |sum_s beta^s (mu_s - mu_bar) dr_dtau_s|
    mu_sd_w = float(np.sqrt(np.dot(disc, (mu_s - mu_bar) ** 2)))
    dr_norm_w = float(np.sqrt(np.dot(disc, dr_dtau ** 2)))
    cs_cov_bound = float(phi_inv * mu_sd_w * dr_norm_w)
    denom_env = max(1.0 - phi_inv * mu_bar, 1e-6)
    score_exact_rhs = (delta_lvl + cov_exact) / denom_env if (1.0 - phi_inv * mu_bar) > 0 else F_at_0

    b_mvt = float(abs(F_at_0) / m_T) if m_T > 0 else float("inf")
    b_cs = float((abs(delta_lvl) + cs_cov_bound) / (denom_env * m_T)) if (m_T > 0 and (1.0 - phi_inv * mu_bar) > 0) else float("inf")
    # Also compute Delta R_t = R_t - R_{t,0} at tau*_0 to contrast with dR_t/dtau = 0!
    pv_delta_r_at_star = float(np.dot(disc, r_p - r_base))
    min_ig_ratio = float(np.min((ig0_p + phi_inv * (r_p - r_base)) / np.maximum(ig0_p, 1e-12)))

    return {
        "T": int(T),
        "tau0": float(tau0),
        "phi_inv": float(phi_inv),
        "eta_g": float(eta_g),
        "delta_g": float(delta_g),
        "inv0_share": float(inv0_share),
        "tau_star_0_pct": float(100.0 * tau_star_0),
        "tau_star_phi_pct": float(100.0 * tau_star_p),
        "signed_shift_pp": float(100.0 * (tau_star_p - tau_star_0)),
        "actual_abs_shift_pp": float(100.0 * actual_shift),
        "curvature_m_T": m_T,
        "F_score_at_star0": float(F_at_0),
        "F_identity_check_rhs": float(score_exact_rhs),
        "mu_0_T": float(mu_s[0]),
        "mu_T_T": float(mu_s[-1]),
        "mu_bar_T": mu_bar,
        "one_minus_phi_mubar": float(1.0 - phi_inv * mu_bar),
        "timing_cov_term": cov_exact,
        "level_weight_term": delta_lvl,
        "pv_incremental_rev_DeltaR_at_star0": pv_delta_r_at_star,
        "ig_floor_binding_at_star0": bool(min_ig_ratio <= 0.10 + 1e-6),
        "bound_mvt_pp": float(100.0 * b_mvt),
        "bound_cs_pp": float(100.0 * b_cs),
        "mvt_bound_holds": bool(actual_shift <= b_mvt + 1e-6),
        "cs_bound_holds": bool(actual_shift <= b_cs + 1e-6),
    }


def exact_dinkelbach_continuation_bounds(
    k_prefix: np.ndarray,
    k_lo: np.ndarray,
    k_hi: np.ndarray,
    dphi: float,
    disc_weights: np.ndarray,
    *,
    tol: float = 1e-12,
    max_iter: int = 80,
) -> dict[str, float]:
    """Compute the EXACT global mathematical infimum and supremum of the output-weighted kernel
    ``K_bar_T[K] = (sum_{t=0}^T w_t e^{-dphi K_t} K_t) / (sum_{t=0}^T w_t e^{-dphi K_t})``
    over the entire continuous box ``K_s in [k_lo[s], k_hi[s]]`` for ``s = H+1 .. T``.

    Uses Dinkelbach (1967) parametric fractional programming: because the denominator is strictly
    positive everywhere on the compact box,
        max_K N(K)/D(K) > lam  <=>  max_K [N(K) - lam * D(K)] > 0,
    and the Lagrangian separates completely across periods ``s`` into 1D scalar problems
        psi_lam(x) = e^{-dphi * x} * (x - lam),  x in [l_s, u_s],
    whose unique stationary point is ``x* = lam + 1/dphi`` (strict global max if dphi > 0,
    strict global min if dphi < 0). Evaluating ``psi_lam`` at ``{l_s, u_s, clip(x*, l_s, u_s)}``
    gives the exact global optimum for every ``lam``, and bisection finds ``K_bar_min`` and
    ``K_bar_max`` to machine precision ``tol`` without relying on heuristic probing.
    """
    kp = np.asarray(k_prefix, dtype=float)
    lo = np.asarray(k_lo, dtype=float)
    hi = np.asarray(k_hi, dtype=float)
    w = np.asarray(disc_weights, dtype=float)
    H1 = len(kp)
    assert len(lo) == len(hi) == len(w) - H1, "Continuation length mismatch"
    assert np.all(lo <= hi + 1e-12), "Lower envelope exceeds upper envelope"
    lo_c = np.minimum(lo, hi)
    hi_c = np.maximum(lo, hi)

    wp = w[:H1]
    wc = w[H1:]
    # Shift exponents by a constant shift_c to prevent overflow/underflow for extreme draws
    all_vals = np.concatenate([kp, lo_c, hi_c])
    k_min_all = float(np.min(all_vals))
    k_max_all = float(np.max(all_vals))
    if k_max_all - k_min_all < 1e-15:
        return {"kbar_min": k_min_all, "kbar_max": k_max_all, "kbar_at_lo": k_min_all, "kbar_at_hi": k_max_all}

    exp_args = -dphi * all_vals
    shift = float(np.max(exp_args))
    ew_p = wp * np.exp(-dphi * kp - shift)
    N0 = float(np.sum(ew_p * kp))
    D0 = float(np.sum(ew_p))

    def _eval_at(kc: np.ndarray) -> float:
        ew = wc * np.exp(-dphi * kc - shift)
        return float((N0 + np.sum(ew * kc)) / (D0 + np.sum(ew)))

    def _opt_lagrangian(lam: float, find_max: bool) -> float:
        base = N0 - lam * D0
        v_lo = np.exp(-dphi * lo_c - shift) * (lo_c - lam)
        v_hi = np.exp(-dphi * hi_c - shift) * (hi_c - lam)
        if abs(dphi) > 1e-12:
            x_star = np.clip(lam + 1.0 / dphi, lo_c, hi_c)
            v_st = np.exp(-dphi * x_star - shift) * (x_star - lam)
            best = np.maximum(np.maximum(v_lo, v_hi), v_st) if find_max else np.minimum(np.minimum(v_lo, v_hi), v_st)
        else:
            best = np.maximum(v_lo, v_hi) if find_max else np.minimum(v_lo, v_hi)
        return float(base + np.sum(wc * best))

    # Bisection for exact global maximum K_bar_max
    a, b = k_min_all - 1e-9, k_max_all + 1e-9
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        if _opt_lagrangian(mid, find_max=True) > 0.0:
            a = mid
        else:
            b = mid
        if b - a <= tol * (1.0 + abs(mid)):
            break
    kbar_max = 0.5 * (a + b)

    # Bisection for exact global minimum K_bar_min
    a, b = k_min_all - 1e-9, k_max_all + 1e-9
    for _ in range(max_iter):
        mid = 0.5 * (a + b)
        if _opt_lagrangian(mid, find_max=False) < 0.0:
            b = mid
        else:
            a = mid
        if b - a <= tol * (1.0 + abs(mid)):
            break
    kbar_min = 0.5 * (a + b)

    kbar_lo = _eval_at(lo_c)
    kbar_hi = _eval_at(hi_c)
    return {
        "kbar_min": float(kbar_min),
        "kbar_max": float(kbar_max),
        "kbar_at_lo": float(kbar_lo),
        "kbar_at_hi": float(kbar_hi),
        "interior_gap_lo": float(max(kbar_lo - kbar_min, 0.0)),
        "interior_gap_hi": float(max(kbar_max - kbar_hi, 0.0)),
    }
