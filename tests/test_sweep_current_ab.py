"""Regression checks for the isolated UnionPlainClip coefficient replay."""
import unittest

import numpy as np

from bug_localization.current_b import rank_current_b
from scripts.analysis.sweep_current_ab import BASE, choose, evaluate, features, metrics, rank


def retrieval(paths):
    return [{"file_path": p, "rank": i, "score": float(len(paths) - i)}
            for i, p in enumerate(paths, 1)]


class WeightStudy(unittest.TestCase):
    def test_rebuild_union_before_truncation_and_stable_ties(self):
        # Only the A path beyond B50 can become the winner as alpha increases.
        paths = [f"f{i}.py" for i in range(51)]
        a, b = retrieval(paths[::-1]), retrieval(paths)
        symbols = dict.fromkeys(paths, ())
        ref = rank_current_b(a, b, "", symbols)
        rows = features(a, b, "", symbols, ref)
        self.assertEqual(len(rows), 51)
        self.assertEqual(rank(rows, *BASE)[0], ref["AB"])
        self.assertEqual(rank(rows, 0., 0.)[0], ref["B"])
        self.assertEqual(rank(rows, 1., 0.)[0][0], paths[-1])

    def test_filtered_fallback_and_short_list(self):
        paths = [f"tests/{i}.py" for i in range(50)] + ["x.py", "y.py"]
        a = b = retrieval(paths)
        symbols = dict.fromkeys(paths, ())
        ref = rank_current_b(a, b, "", symbols)
        order, scores = rank(features(a, b, "", symbols, ref), *BASE)
        self.assertEqual(scores, {"x.py": .5, "y.py": 0.})
        values = metrics(order, {"x.py", "missing.py"}, order, set(order))
        self.assertEqual((values[0], values[7], values[8]), (.5, .5, 0))

    def test_default_wins_exact_tie_and_test_is_out_of_scope(self):
        grid = [(0, 0), (.35, .5), BASE]
        self.assertEqual(choose({k: np.ones((3, 1)) for k in grid}, grid), BASE)
        with self.assertRaises(ValueError):
            evaluate(None, "test", grid)
