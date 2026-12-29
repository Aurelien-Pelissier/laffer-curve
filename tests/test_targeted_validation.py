"""Structural horizon validation. Run with python -m pytest tests/test_targeted_validation.py."""
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import targeted_validation as v
import numpy as np


class ValidationTests(unittest.TestCase):
    def test_six_training_horizons_and_sign_neutral_first_stage(self):
        target = np.r_[np.full(6, -.5), np.zeros(24)]
        for memory in [True, False]:
            estimate = v.fit_structural(target, np.eye(30)*.01, np.ones(4), memory=memory)
            self.assertTrue((estimate["pass_through"] < 0).all())
            np.testing.assert_allclose(estimate["pred"], 0., atol=1e-7)
            self.assertEqual(estimate["unit"].shape, (31,))
            with self.assertRaises(ValueError):
                v.fit_structural(np.zeros(35), np.eye(35), np.ones(4), memory=memory)
        with self.assertRaises(ValueError):
            v.benchmarks(np.zeros(11), np.ones(11))

    def test_paired_jackknife_and_joint_tests(self):
        gen = np.random.default_rng(2026)
        z = gen.normal(size=(16, 5))
        z[:, 1:] += z[:, :1]
        rows = np.concatenate([z.mean(axis=0)[None], (z.sum(axis=0) - z)/15])
        np.testing.assert_allclose(v.jackknife(rows), np.cov(z.T)/16)
        r = v.test_errors(rows)
        np.testing.assert_allclose(r["mean_se"], z.mean(axis=1).std(ddof=1)/4)
        for k in ["p_joint", "p_mean", "p_mean_sign"]:
            np.testing.assert_allclose(r[k], v.test_errors(-rows)[k])
        # With 16 countries, the exact sign enumeration has 65,536 rows.
        self.assertEqual(v.signs(16).shape, (65536, 16))

    def test_convolution_uses_early_pass_through(self):
        tax = np.array([.4, .7, .8, .6, .3, .4, .7, .2, .5, .4, .4])
        extra_step = np.r_[np.zeros(6), np.full(5, 2.3)]
        err = np.convolve(extra_step, np.diff(tax, prepend=0.))[6:11]
        np.testing.assert_allclose(err, tax[:5]*2.3)
        result = v.bias_shift(np.tile(err, (17, 1)), np.tile(tax[:5], (17, 1)))
        self.assertAlmostEqual(result["delta"], 2.3)
        self.assertAlmostEqual(result["residual_rmse"], 0.)

    def test_zero_kernel_gives_static_fiscal_return(self):
        result = v.fiscal(np.zeros((2, 31)), np.array([.1, 1.5]))
        self.assertAlmostEqual(result["sfr_at_tau0_median"], 1.)
        self.assertEqual(result["tau_star_median"], .8)

    @unittest.skipUnless((v.OUT / "scenarios_30y.csv").exists(), "Run the targeted validation first")
    def test_paired_output_matches_raw_deletions(self):
        runs = json.loads((v.OUT / "refits.json").read_text(encoding="utf-8"))
        errors = np.stack([np.concatenate([np.subtract(data["y"], data["pred"]["memory"])
                                           for data in pair.values()]) for pair in runs.values()])
        table = v.pd.read_csv(v.OUT / "tests.csv").set_index(["panel", "model"])
        actual = table.loc[("paired", "memory")]
        np.testing.assert_allclose(actual["mean_error"], errors[0].mean())
        np.testing.assert_allclose(actual["mean_se"], np.sqrt(15/16*16)*errors[1:].mean(axis=1).std())
        self.assertTrue(0 < actual["p_joint"] < 1)
        scenarios = v.pd.read_csv(v.OUT / "scenarios_30y.csv")
        chosen = scenarios[(scenarios.panel == "paired") & (scenarios.model == "memory")]
        self.assertEqual(set(chosen.scenario), {"persistent", "half", "fade_5y", "lo95", "hi95"})
        np.testing.assert_allclose(chosen.first_h, 11)
        self.assertTrue((chosen.tau_star_median.between(.05, .8)).all())

    @unittest.skipUnless((v.OUT / "refits.json").exists(), "Run the targeted validation first")
    def test_replication_and_holdout(self):
        runs = json.loads((v.OUT / "refits.json").read_text(encoding="utf-8"))
        self.assertEqual(len(runs), 17)
        v.check_s17(runs["full"])
        for panel in runs["full"].values():
            pred = panel["pred"]
            y = np.asarray(panel["y"])
            self.assertEqual(int(sum(y > pred["S17_upper"])), 4)
            self.assertEqual(int(sum(y > pred["memory"])), 5)
            fit = panel["fits"]["memory"]
            path = np.pad(fit["pass_through"], (0, 5), mode="edge")
            forecast = np.convolve(fit["unit"], np.diff(path, prepend=0.))[6:11]
            np.testing.assert_allclose(forecast, pred["memory"])
        result = v.fiscal(*v.paper_kernel(runs["full"]["AFG"]["alpha"]))
        self.assertAlmostEqual(result["tau_star_median"], .38)
        self.assertAlmostEqual(result["sfr_at_tau0_median"], .0550683287)


if __name__ == "__main__":
    unittest.main()
