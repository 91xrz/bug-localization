import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from rghr_edge_controls import degrees, perturb, support


class EdgeControlsTest(unittest.TestCase):
    def test_outside_caller_and_missing_support(self):
        # Caller 6 is outside the head and more specific than caller 0.
        edges = {(0, 1), (0, 2), (6, 1)}
        np.testing.assert_allclose(support(edges, 3), [0, 1/math.sqrt(1+math.log(2)),
                                                        1/math.sqrt(1+math.log(2))])
        np.testing.assert_array_equal(support(set(), 2), [0, 0])

    def test_randomizations_are_reproducible_and_loop_free(self):
        edges = {(i, (i+1) % 32) for i in range(32)} | {(0, 3), (3, 10)}
        controls = perturb(edges, 35, 100)
        self.assertEqual(controls, perturb(edges, 35, 100))
        for variant in controls.values():
            self.assertNotEqual(edges, variant)
            self.assertEqual(len(variant), len(edges))
            self.assertTrue(all(i != j for i, j in variant))
        self.assertEqual(degrees(controls['degree']), degrees(edges))
        self.assertNotEqual(degrees(controls['permutation']), degrees(edges))
