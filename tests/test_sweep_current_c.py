"""C-weight study invariants independent of model and prediction assets."""
from fractions import Fraction
import unittest

from scripts.analysis.sweep_current_c import (
    BASE, CONTROLS, GRID, choose, evaluate, inventory, rerank, shortlist, table,
)
from bug_localization.shared_lora import fuse


class CurrentCWeights(unittest.TestCase):
    def setUp(self):
        self.order = list('bacdefghijk')
        self.z = dict.fromkeys(self.order, 1.)
        self.u = dict.fromkeys(self.order[:10], 0.)
        self.u['g'] = 2.
        self.p = dict.fromkeys(self.order, 0.)
        self.p['a'] = 1.
        self.p['k'] = 1.5
        self.args = (self.order, self.z, self.u, self.p)

    def test_full_grid_preserves_head_and_tail(self):
        self.assertEqual(len(set(GRID)), 378)
        self.assertEqual(rerank(*self.args, *BASE), fuse(*self.args))
        self.assertEqual(rerank(*self.args, *CONTROLS['max']), self.order)
        self.assertEqual(rerank(*self.args, *CONTROLS['no_joint'])[:2], ['a', 'b'])
        self.assertEqual(rerank(*self.args, *CONTROLS['no_prior'])[:2], ['g', 'b'])
        for pair in GRID:
            ranked = rerank(*self.args, *pair)
            self.assertEqual(set(ranked[:10]), set(self.order[:10]))
            self.assertEqual(ranked[10:], ['k'])

    def test_complete_denominator_and_changes(self):
        rows = [dict(status='ok', gold=['a', 'missing.py']), dict(status='failed', gold=['a'])]
        cases = [(self.args, fuse(*self.args)), (([], {}, {}, {}), [])]
        values, sums = evaluate(rows, cases, [BASE, (0, 0)])
        self.assertEqual(sums[BASE], Fraction(1, 2))
        self.assertEqual(sums[(0, 0)], Fraction(1, 4))
        default, max_only = table(values, sums, CONTROLS)
        self.assertEqual(default['MAP@10'], .25)
        self.assertEqual(max_only['broken_top1'], 1)
        self.assertEqual(max_only['order_changed'], 1)
        self.assertEqual(max_only['delta_map'], -.125)

    def test_exact_ties_and_separate_axes(self):
        scores = dict.fromkeys(GRID, Fraction(1))
        self.assertEqual(set(shortlist(scores).values()), {BASE})
        scores[(.45, 4)] += Fraction(1, 10**20)
        scores[(.25, 6)] += 1
        scores[(.7, 8)] += 2
        picks = shortlist(scores)
        self.assertEqual(picks['beta_only'], (.45, 4))
        self.assertEqual(picks['lambda_only'], (.25, 6))
        self.assertEqual(picks['joint'], (.7, 8))
        scores[(0, 4)] += 4
        self.assertEqual(choose(scores, picks.values()), (.7, 8))

    def test_reject_test_split_before_loading(self):
        with self.assertRaises(ValueError):
            inventory('test')
