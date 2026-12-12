"""Accounting, exhaustive success patterns, and frozen-head ablation checks."""
import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('capacity_stage_gains', ROOT / 'scripts/analysis/analyze_capacity_stage_gains.py')
a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a)


class CapacityStageGainsChecks(unittest.TestCase):
    def test_decomposition_retains_smaller_positive_refinement(self):
        d = a.decomposition(.60, .66, .71, .73)
        self.assertAlmostEqual(d['stage1_Max_delta'], .11)
        self.assertAlmostEqual(d['small_refinement_gain'], .06)
        self.assertAlmostEqual(d['large_refinement_gain'], .02)
        self.assertAlmostEqual(d['stage2_gain_difference'], -.04)
        self.assertAlmostEqual(d['final_delta'], .07)
        self.assertAlmostEqual(d['identity_residual'], 0.)

    def test_four_patterns_are_disjoint_and_ignore_non_gains(self):
        found = [a.new_top1_pattern(old, 0, new, 1) for old in (0, 1) for new in (0, 1)]
        self.assertEqual(found, list(a.PATTERNS))
        for old in (0, 1):
            for new in (0, 1):
                for old_final, new_final in ((0, 0), (1, 0), (1, 1)):
                    self.assertIsNone(a.new_top1_pattern(old, old_final, new, new_final))

    def test_four_frozen_head_ablation_patterns(self):
        for b, c, expected in ((1., 1., 'both_alone_succeed'),
                                (1., .2, 'joint_alone_only'),
                                (.2, 1., 'prior_alone_only'),
                                (.5, .5, 'both_needed')):
            with self.subTest(expected=expected):
                base = ['wrong', 'correct', 'tail']
                z = {'wrong': 1., 'correct': 0., 'tail': -10.}
                u = {'wrong': 0., 'correct': b / .25, 'tail': -10.}
                p = {'wrong': 0., 'correct': c / 4, 'tail': 0.}
                final = a.rank_head(base, z, u, p)
                self.assertEqual(final[0], 'correct')
                r = a.stage2_rescue(base, final, ['correct'], z, u, p)
                self.assertEqual(r['ablation_pattern'], expected)
                self.assertAlmostEqual(r['margin_components']['sum'], -.75 + b + c)
                self.assertEqual(r['wrong_Max_leader'], 'wrong')

    def test_ablations_use_any_gold_and_full_head_not_just_final_pair(self):
        base = ['wrong', 'goldA', 'goldB', 'other']
        z = dict(zip(base, (2., 1., 0., -1.)))
        u = dict(zip(base, (0., 0., 12., -10.)))
        p = dict(zip(base, (0., .5, 0., 0.)))
        final = a.rank_head(base, z, u, p)
        self.assertEqual(final[0], 'goldB')
        r = a.stage2_rescue(base, final, ['goldA', 'goldB'], z, u, p)
        self.assertEqual(r['drop_u_winner'], 'goldA')
        self.assertEqual(r['drop_prior_winner'], 'goldB')
        self.assertEqual(r['ablation_pattern'], 'both_alone_succeed')

    def test_stable_tie_cannot_rescue_wrong_Max_leader(self):
        base = ['wrong', 'gold']
        z, u, p = {'wrong': 1., 'gold': 0.}, {'wrong': 0., 'gold': 3.}, {'wrong': 0., 'gold': 0.}
        final = a.rank_head(base, z, u, p)
        self.assertEqual(final, base)
        self.assertIsNone(a.stage2_rescue(base, final, ['gold'], z, u, p))

    def test_head_membership_and_tail_are_explicit_invariants(self):
        base = [str(i) for i in range(12)]
        a.invariant(base, list(reversed(base[:10])) + base[10:])
        with self.assertRaisesRegex(ValueError, 'membership'):
            a.invariant(base, base[:9] + [base[10], base[9], base[11]])
        with self.assertRaisesRegex(ValueError, 'tail'):
            a.invariant(base, base[:10] + list(reversed(base[10:])))


if __name__ == '__main__':
    unittest.main()
