from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from bug_localization.bounded_c import score_components, stable_order


class BoundedCFusionTests(unittest.TestCase):
    def test_equal_normalized_model_scores_preserve_input_order(self):
        # Two different z/u pairs have the exact same rational min-max sum.
        z = [4.75, 1.375, 1., 1.25]
        u = [3.75, -1.5625, .875, -4.375]
        np.testing.assert_array_equal(stable_order(z, u, [0.] * 4, "minmax", .4, drop=2),
                                      [0, 1, 2, 3])

    def test_normalization_does_not_split_equal_model_scores_in_ablation(self):
        # The first two files have exactly equal raw model scores; the first
        # must remain first when p is removed, regardless of normalization.
        z, u, p = [5., 4.875, -2.], [1.375, 1.75, -7.], [.4, .8, .1]
        for method, parameter in (("raw", None), ("common_affine", None),
                                  ("centered_clip", 12.)):
            with self.subTest(method=method):
                np.testing.assert_array_equal(stable_order(z, u, p, method, parameter, drop=2), [0, 1, 2])

    def setUp(self):
        self.z = np.array([-7., -3., 0., 1., 8.])
        self.u = np.array([-9., 3., -4., 2., 6.])
        self.p = np.array([.5, 1., .25, 1.5, 0.])

    def score(self, method, parameter=None, **overrides):
        return score_components(overrides.get("z", self.z),
                                overrides.get("u", self.u),
                                overrides.get("p", self.p), method, parameter)

    def test_common_affine_is_only_an_order_preserving_control(self):
        raw = self.score("raw").sum(axis=1)
        bounded = self.score("common_affine").sum(axis=1)
        np.testing.assert_array_equal(np.argsort(-raw, kind="stable"),
                                      np.argsort(-bounded, kind="stable"))
        denominator = .75 * np.ptp(self.z) + .25 * np.ptp(self.u) + 4 * np.ptp(self.p)
        np.testing.assert_allclose(np.diff(bounded) * denominator, np.diff(raw),
                                   rtol=1e-14, atol=1e-14)

    def test_clipping_preserves_raw_differences_until_a_bound_is_reached(self):
        threshold = 12.
        raw = self.score("raw").sum(axis=1)
        bounded = self.score("centered_clip", threshold).sum(axis=1)
        np.testing.assert_allclose(np.diff(bounded) * (2 * threshold + 6),
                                   np.diff(raw), rtol=1e-14, atol=1e-14)
        np.testing.assert_array_equal(np.argsort(-raw, kind="stable"),
                                      np.argsort(-bounded, kind="stable"))

    def test_small_threshold_allows_bounded_prior_to_outweigh_extreme_logit(self):
        z, u, p = [0., 1e300], [0., 0.], [1.5, 0.]
        raw = score_components(z, u, p, "raw").sum(axis=1)
        bounded = score_components(z, u, p, "centered_clip", 2.).sum(axis=1)
        self.assertGreater(raw[1], raw[0])
        self.assertGreater(bounded[0], bounded[1])

    def test_centered_methods_are_invariant_to_logit_offsets(self):
        for method, parameter in (("common_affine", None), ("minmax", .4),
                                  ("centered_clip", 6.), ("centered_tanh", 6.)):
            with self.subTest(method=method):
                np.testing.assert_allclose(self.score(method, parameter),
                    self.score(method, parameter, z=self.z + 1000, u=self.u - 370),
                    rtol=1e-14, atol=1e-14)

    def test_minmax_is_invariant_to_separate_positive_affine_changes(self):
        np.testing.assert_allclose(self.score("minmax", .4),
            self.score("minmax", .4, z=self.z * 3 + 20, u=self.u / 2 - 17),
            rtol=1e-14, atol=1e-14)

    def test_extreme_finite_logits_stay_bounded_without_overflow(self):
        z = [-1.7e308, -1e308, 0., 1e308, 1.7e308]
        u = z[::-1]
        variants = [("common_affine", None), ("minmax", .4)]
        variants += [(method, threshold) for method in ("centered_clip", "centered_tanh")
                     for threshold in (1e-308, 6., 1.7e308)]
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for method, parameter in variants:
                with self.subTest(method=method, parameter=parameter):
                    components = self.score(method, parameter, z=z, u=u)
                    self.assertTrue(np.isfinite(components).all())
                    self.assertTrue((components >= 0).all())
                    self.assertTrue((components.sum(axis=1) <= 1 + 1e-15).all())

    def test_constant_signals_and_empty_head(self):
        for method, parameter in (("raw", None), ("common_affine", None),
                                  ("minmax", .4), ("centered_clip", 6.),
                                  ("centered_tanh", 6.)):
            with self.subTest(method=method):
                empty = score_components([], [], [], method, parameter)
                self.assertEqual(empty.shape, (0, 3))
                constant = score_components([3.] * 5, [-4.] * 5, [1.] * 5,
                                            method, parameter).sum(axis=1)
                np.testing.assert_array_equal(np.argsort(-constant, kind="stable"),
                                              np.arange(5))
        normalized = score_components([3., 3.], [-4., -4.], [.5, 1.5], "minmax", .4)
        self.assertFalse(normalized[:, :2].any())
        self.assertGreater(normalized[1].sum(), normalized[0].sum())

    def test_invalid_inputs_are_rejected(self):
        for override in ({"z": [1., 2.]}, {"u": [[1., 2., 3., 4., 5.]]},
                         {"z": [0., 1., 2., 3., np.inf]}, {"p": [-.01] * 5},
                         {"p": [1.5001] * 5}, {"p": [np.nan] * 5}):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.score("centered_clip", 6., **override)
        for method, parameter in (("unknown", None), ("minmax", None),
                                  ("minmax", -.1), ("minmax", 1.1),
                                  ("centered_clip", 0), ("centered_tanh", -1),
                                  ("centered_clip", np.inf), ("raw", 3)):
            with self.subTest(method=method, parameter=parameter), self.assertRaises(ValueError):
                self.score(method, parameter)


if __name__ == "__main__":
    unittest.main()
