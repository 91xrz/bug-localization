"""Joint-stage leakage, signed-margin and fixed-head invariants."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.joint_margin_data import describe_rows, fused_order, joint_pairs, teacher_labels


def fixture(size=10):
    order = ['gold.py', 'wrong.py'] + [f'other{i}.py' for i in range(max(0, size - 2))]
    order = order[:size]
    z = {p: (4. if i == 0 else 3. if i == 1 else -float(i)) for i, p in enumerate(order)}
    prior = dict.fromkeys(order, 0.)
    baseline = {p: (-10. if i == 0 else 0.) for i, p in enumerate(order[:10])}
    return {'id': 'repo#1@commit', 'split': 'train', 'status': 'ok', 'head': order[:10],
            'max_order': order, 'max_scores': z, 'prior': prior, 'gold': ['gold.py'],
            'baseline_joint_scores': baseline, 'baseline_final_order': fused_order(order, z, baseline, prior),
            'teacher_joint_scores': {}, 'teacher_final_order': [], 'joint_hard': None,
            'max_hard': False, 'pairs': []}


class JointMarginDataTests(unittest.TestCase):
    def test_rescue_anchor_can_have_negative_teacher_margin(self):
        row = fixture()
        teacher = dict.fromkeys(row['head'], 0.)
        teacher['gold.py'] = -1.
        row = teacher_labels(row, teacher)
        self.assertTrue(row['joint_hard'])
        self.assertEqual(row['baseline_final_order'][0], 'wrong.py')
        self.assertEqual(row['teacher_final_order'][0], 'gold.py')
        pairs = joint_pairs(row)
        self.assertEqual(pairs[0], {'left': 'gold.py', 'right': 'wrong.py', 'target': -1., 'kind': 'joint_rescue'})
        self.assertEqual(len(pairs), 12)
        self.assertEqual(len({frozenset((p['left'], p['right'])) for p in pairs}), 12)
        self.assertEqual({f for p in pairs for f in (p['left'], p['right'])}, set(row['head']))
        for pair in pairs:
            self.assertEqual(pair['target'], teacher[pair['left']] - teacher[pair['right']])

    def test_zero_teacher_margin_is_kept_when_full_c_rescues(self):
        row = fixture()
        row = teacher_labels(row, dict.fromkeys(row['head'], 0.))
        self.assertTrue(row['joint_hard'])
        pairs = joint_pairs(row)
        self.assertEqual(pairs[0]['target'], 0.)
        self.assertTrue(all(p['target'] == 0. for p in pairs))

    def test_reports_without_gold_head_still_get_equal_pair_budget(self):
        row = fixture()
        row['gold'] = ['missing.py']
        scores = {p: -i * .125 for i, p in enumerate(row['head'])}
        row = teacher_labels(row, scores)
        self.assertFalse(row['joint_hard'])
        pairs = joint_pairs(row)
        self.assertEqual(len(pairs), 12)
        self.assertEqual({f for p in pairs for f in (p['left'], p['right'])}, set(row['head']))
        self.assertEqual(pairs, joint_pairs(copy.deepcopy(row)))

    def test_small_heads_use_all_available_unique_pairs(self):
        row = fixture(3)
        row = teacher_labels(row, dict.fromkeys(row['head'], 0.))
        pairs = joint_pairs(row)
        self.assertEqual(len(pairs), 3)
        one = fixture(1)
        one = teacher_labels(one, {'gold.py': 0.})
        self.assertEqual(joint_pairs(one), [])

    def test_test_labels_and_validation_pairs_are_rejected(self):
        row = fixture()
        row['split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'Test reports'):
            teacher_labels(row, dict.fromkeys(row['head'], 0.))
        row['split'] = 'validation'
        row = teacher_labels(row, dict.fromkeys(row['head'], 0.))
        with self.assertRaisesRegex(ValueError, 'Only training'):
            joint_pairs(row)

    def test_fusion_keeps_membership_tail_and_stable_max_ties(self):
        row = fixture(12)
        z = dict.fromkeys(row['max_order'], 0.)
        prior = dict.fromkeys(row['max_order'], 0.)
        order = fused_order(row['max_order'], z, dict.fromkeys(row['head'], 0.), prior)
        self.assertEqual(order, row['max_order'])
        with self.assertRaisesRegex(ValueError, 'exactly the frozen head'):
            fused_order(row['max_order'], z, dict.fromkeys(row['max_order'], 0.), prior)

    def test_hard_cross_and_anchor_signs_remain_distinguishable(self):
        row = fixture()
        teacher = dict.fromkeys(row['head'], 0.)
        teacher['gold.py'] = -1.
        row = teacher_labels(row, teacher)
        row['pairs'] = joint_pairs(row)
        stats = describe_rows([row])
        self.assertEqual(stats['hard_cross'], {'max0_joint1': 1})
        self.assertEqual(stats['rescue_anchor_signs'], {'negative': 1})
        self.assertEqual(stats['head_fully_covered_reports'], 1)


if __name__ == '__main__':
    unittest.main()
