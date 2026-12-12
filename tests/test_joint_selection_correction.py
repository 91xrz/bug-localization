"""Regression checks for the observed544/800 floating-point tie bug."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts/experiments'), str(ROOT / 'src')]
from correct_joint_margin_selection import choose_setting, exact_metrics


class ExactSelectionTests(unittest.TestCase):
    def candidate(self, lr, epoch, top, ap, legacy_float):
        return {'learning_rate': lr, 'epoch': epoch, 'mean_C_Top1': legacy_float,
                'mean_C_Top1_exact': str(top), 'mean_C_MAP@10_exact': str(ap)}

    def test_equal_hit_counts_use_map_despite_unequal_float_means(self):
        a = self.candidate(2e-5, 2, Fraction(274 + 270, 800), Fraction('0.690588712'), .68)
        b = self.candidate(5e-5, 2, Fraction(273 + 271, 800), Fraction('0.691301956'), .6799999999999999)
        self.assertIs(choose_setting([a, b]), b)

    def test_one_extra_hit_has_priority_over_map(self):
        a = self.candidate(2e-5, 2, Fraction(545, 800), Fraction('0.60'), .68125)
        b = self.candidate(5e-5, 2, Fraction(544, 800), Fraction('0.80'), .68)
        self.assertIs(choose_setting([a, b]), a)

    def test_remaining_ties_keep_earlier_epoch_then_smaller_lr(self):
        entries = [self.candidate(lr, epoch, Fraction(17, 25), Fraction(7, 10), .68)
                   for lr, epoch in [(2e-5, 3), (5e-5, 2), (2e-5, 2)]]
        self.assertIs(choose_setting(entries), entries[2])

    def test_exact_ap_uses_all_gold_even_when_missing_from_head(self):
        top, ap = exact_metrics(['wrong', 'a', 'b'], ['a', 'b', 'missing'])
        self.assertEqual(top, 0)
        self.assertEqual(ap, Fraction(7, 18))


if __name__ == '__main__':
    unittest.main()
