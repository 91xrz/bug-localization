import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bug_localization.head_distillation import batches, objective, rank_head


class HeadDistillationTests(unittest.TestCase):
    def test_guarded_distillation_does_not_teach_inverted_gold_pair(self):
        x = torch.tensor([0., 0.], requires_grad=True)
        gold = objective(x, [True, False], None, 'supervised')
        raw = objective(x, [True, False], [1, 0], 'distill_raw')
        guarded = objective(x, [True, False], [1, 0], 'distill_guarded', protection_weight=0)
        self.assertTrue(torch.equal(gold, guarded))
        self.assertGreater(raw.item(), gold.item())
        grad, = torch.autograd.grad(guarded, x)
        self.assertLess(grad[0].item(), 0)
        self.assertGreater(grad[1].item(), 0)

    def test_invalid_or_failed_teacher_is_not_a_target(self):
        x = torch.tensor([1., 0.])
        self.assertEqual(objective(x, [True, False], None, 'supervised').item(),
                         objective(x, [True, False], None, 'distill_raw').item())
        with self.assertRaisesRegex(ValueError, 'exact permutation'):
            objective(x, [True, False], [0, 0], 'distill_raw')

    def test_head_membership_and_baseline_rejection(self):
        paths = ['a.py', 'b.py', 'c.py']
        self.assertEqual(rank_head(paths, [0., 3., 1.], [3., 2., 1.], 0), paths)
        rank = rank_head(paths, [0., 3., 1.], [3., 2., 1.], 1)
        self.assertEqual(rank, ['b.py', 'c.py', 'a.py'])
        self.assertEqual(set(rank), set(paths))

    def test_length_buckets_cover_all_documents_once(self):
        ids = [[0]*n for n in (100, 900, 200, 4096, 800)]
        groups = list(batches(ids, 2048))
        self.assertEqual(sorted(i for group in groups for i in group), list(range(5)))
        self.assertTrue(all(len(group) == 1 or max(len(ids[i]) for i in group)*len(group) <= 2048 for group in groups))


if __name__ == '__main__':
    unittest.main()
