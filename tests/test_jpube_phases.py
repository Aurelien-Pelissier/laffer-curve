"""Comprehensive verification suite for the 5-Phase JPubE research modules
(jpube_phase1, jpube_phase3, jpube_phase4, jpube_phase5) and persisted outputs."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from laffer_curve.jpube_phase1 import cr2_bell_mccaffrey, simultaneous_sup_t_bands
from laffer_curve.jpube_phase4 import _solve_lp_bounds_single, _toeplitz_lower

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"


def _assert_all_finite(obj, path="root"):
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _assert_all_finite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_all_finite(v, f"{path}[{i}]")


def test_cr2_bell_mccaffrey_and_satterthwaite_df():
    """Verify CR2 SE is positive and Satterthwaite df lies strictly in [1, G-1]."""
    rng = np.random.default_rng(42)
    G, T = 12, 20
    ent = np.repeat(np.arange(G), T)
    X = rng.normal(size=(G * T, 3))
    y = 1.5 * X[:, 0] - 0.7 * X[:, 1] + rng.normal(scale=1.0, size=G * T)
    res = cr2_bell_mccaffrey(y, X, ent, 0)
    assert res["se_cr2"] > 0.0
    assert 1.0 <= res["df_bm"] <= G - 1.0
    assert 0.0 <= res["p_cr2"] <= 1.0
    assert res["ci90_lo_cr2"] < res["beta"] < res["ci90_hi_cr2"]


def test_simultaneous_sup_t_wider_than_pointwise():
    """Simultaneous sup-t critical value over K > 1 horizons must exceed marginal quantiles."""
    rng = np.random.default_rng(7)
    est = np.zeros(5)
    boot = rng.normal(size=(2000, 5))
    se = np.ones(5)
    res = simultaneous_sup_t_bands(est, boot, se, alpha=0.10)
    assert res["c_sup_t"] > res["c_pointwise_norm"]
    for lo, hi in zip(res["lo"], res["hi"]):
        assert lo < 0.0 < hi


def test_lp_partial_id_monotone_in_epsilon_and_unbounded_at_inf():
    """Verify LP partial-ID interval [K_lo, K_hi] widens monotonically with eps and is unbounded at eps=inf."""
    th_tau = np.array([0.5, 0.6, 0.55, 0.5, 0.45])
    th_y = np.array([-0.4, -0.9, -1.1, -1.2, -1.3])
    w = np.ones(5) / 5.0
    lo0, hi0, ok0 = _solve_lp_bounds_single(th_tau, th_y, w, class_name="persistent_box", eps=0.0)
    lo1, hi1, ok1 = _solve_lp_bounds_single(th_tau, th_y, w, class_name="persistent_box", eps=0.25)
    lo2, hi2, ok2 = _solve_lp_bounds_single(th_tau, th_y, w, class_name="persistent_box", eps=0.50)
    lo_inf, hi_inf, ok_inf = _solve_lp_bounds_single(th_tau, th_y, w, class_name="unrestricted", eps=float("inf"))
    assert ok0 and ok1 and ok2 and ok_inf
    assert abs(lo0 - hi0) < 1e-8
    # Exact deconvolution check
    k_ex = np.linalg.solve(_toeplitz_lower(th_tau), -th_y)
    assert abs(lo0 - float(w @ np.cumsum(k_ex))) < 1e-8
    assert lo2 <= lo1 <= lo0 <= hi0 <= hi1 <= hi2
    assert np.isneginf(lo_inf) and np.isposinf(hi_inf)


@pytest.mark.parametrize(
    "fname",
    [
        "jpube_phase1_attenuation.json",
        "jpube_phase3_identification.json",
        "jpube_phase4_partial_id.json",
        "jpube_phase5_welfare.json",
    ],
)
def test_phase_outputs_exist_and_finite(fname: str):
    p = RESULTS / fname
    assert p.exists(), f"Missing output {p}"
    data = json.loads(p.read_text())
    _assert_all_finite(data, fname)


def test_phase1_exact_identities_and_common_sample():
    d = json.loads((RESULTS / "jpube_phase1_attenuation.json").read_text())
    # Common-sample direct cumulative log LP must match horizon-summed common-sample LP to 1e-6!
    for sp in ("afg_aug", "adler_oecd16", "adler_oecd17"):
        assert d["analysis_1b_common_sample"][sp]["common_summed_vs_direct_Q10_diff"] < 1e-6
    # Log & level accounting identities must hold to machine precision!
    for row in d["analysis_1c_decomposition"]["by_horizon_log_identity"]:
        assert row["identity_gap"] < 1e-6
    for row in d["analysis_1c_decomposition"]["by_horizon_level_identity"]:
        assert row["identity_gap"] < 1e-6
    for row in d["analysis_1c_decomposition"]["by_horizon_tax_heads"]:
        assert row["sum_gap"] < 1e-6


def test_phase4_continuation_ordering_and_unbounded_class5():
    d = json.loads((RESULTS / "jpube_phase4_partial_id.json").read_text())
    assert d["analysis_5a_partial_id_lp"]["class5_unrestricted_zeta"]["verified_unbounded"] is True
    aud = d["analysis_5c_extrapolation_validation"]["continuation_ordering_and_sharpness_audit"]
    assert aud["n_draw_country_cells_checked"] == 19200
    assert aud["n_sorted_ordering_violations"] == 0
    assert aud["max_gap_draw_wise_vs_sharp_common"] < 1e-4


def test_phase5_table_reconciliation_and_inkind_common_sample():
    d = json.loads((RESULTS / "jpube_phase5_welfare.json").read_text())
    rec = d["analysis_7a_liability_and_reconciliation"]["main_vs_welfare_table_reconciliation"]
    # Harmonized Step B at T=1 matches Main Table 2 Step A within 0.01 pp of GDP!
    assert abs(rec["stepA_main_table_summed_LP_2019"]["1"]["D_pct_gdp0"] - rec["stepB_harmonized_direct_cum_16ctrls_breaks_2019"]["1"]["D_pct_gdp0"]) < 0.01
    # Direct B7N - B6N test runs on identical common sample across all 16 countries!
    b76 = d["analysis_7c_inkind_direct_test"]["naag_B7N_vs_B6N_common_sample_joint_spend"]["by_horizon"]
    assert any(r["h"] == 10 and r["n_countries_common"] == 16 for r in b76)
