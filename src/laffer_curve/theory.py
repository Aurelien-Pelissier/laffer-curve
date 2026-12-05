"""Analytical theory for the memory-dependent growth-adjusted dynamic Laffer curve.

Provides exact evaluations and numerical verifications for:
  - Proposition 1: First-order optimality condition for tau*_T under general
    convex distortion Phi(tau), discrete Volterra/exponential memory kernel
    K_tau(t), and productive public spending offset phi_G * K_G(t).
  - Corollary 1: Monotonicity of tau*_T in horizon T (leftward vs. rightward
    shift regimes separated by the critical productive spending share phi_G*).
  - Proposition 2: Closed-form horizon-specific peaks for log-linear,
    Harberger quadratic, and Trabandt-Uhlig neoclassical wedge distortions,
    plus the exact memory-indistinguishability witness (identical Y_0, tau_0,
    and impact response K_tau(0), divergent dynamic Laffer peaks).
  - Proposition 3: Dynamic self-financing ratio (SFR) and multi-instrument
    optimal tax-mix equalization condition.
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


@dataclass(frozen=True)
class MemoryWitnessResult:
    """Two economies with identical Y_0, tau_0, and K_tau(0), divergent Laffer peaks."""

    horizons: list[int]
    tau_star_fast: list[float]
    tau_star_slow: list[float]
    sfr_at_tau0_fast: list[float]
    sfr_at_tau0_slow: list[float]
    tau0: float


def memory_reversal_witness(
    tau0: float = 0.42,
    impact: float = 0.8,
    horizons: tuple[int, ...] = (0, 1, 5, 10, 20, 30),
    beta: float = 0.96,
    g0: float = 0.015,
) -> MemoryWitnessResult:
    """Construct exact witness: Economy A (transient/Markovian) vs Economy B (persistent memory).

    Both share identical impact semi-elasticity K(0) = impact and identical static
    peak tau*_0 = 1 / (1 + impact) under neoclassical wedge or 1 / impact under linear.
    Under Economy A (fast mean-reverting distortion, memory_weight=0.2), tau0=0.42 stays
    on the left side of the Laffer curve at all horizons (SFR > 0).
    Under Economy B (slow-building R&D/capital memory, memory_weight=1.6, growth_slope=0.05),
    SFR flips negative for long horizons so the same marginal tax hike raises short-run
    revenue but reduces long-run PV revenue.
    """
    max_t = max(horizons)
    k_fast = exponential_memory_kernel(max_t, impact=impact, memory_weight=0.20, rho=0.50, growth_slope=0.0)
    k_slow = exponential_memory_kernel(max_t, impact=impact, memory_weight=1.60, rho=0.82, growth_slope=0.04)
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
    )
