import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from bug_localization.head_distillation import objective
from bug_localization.pointwise_distillation import descending_midranks, guarded_pairs, pilot_objective
from train_pointwise_pilot import replay_update


class PointwiseDistillationTests(unittest.TestCase):
    def test_strict_scores_match_original_joint_loss_and_gradient(self):
        raw = [60, 90, 25, 50]
        ranks = descending_midranks(raw)
        self.assertEqual(ranks, [1, 0, 3, 2])
        scores = torch.tensor([.2, .1, -.3, 1.], dtype=torch.float64, requires_grad=True)
        for labels in ([True, False, False, True], [False, True, False, True]):
            exact = objective(scores, labels, ranks, 'distill_guarded')
            got = pilot_objective(scores, labels, ranks)
            torch.testing.assert_close(got, exact)
            gx, = torch.autograd.grad(got, scores)
            gy, = torch.autograd.grad(exact, scores)
            torch.testing.assert_close(gx, gy)

    def test_ties_have_no_direction_and_conflicts_are_dropped(self):
        labels = [True, False, True, False]
        ranks = descending_midranks([80, 80, 20, 10])
        self.assertEqual(ranks, [.5, .5, 2, 3])
        weights = {(a, b): w for a, b, w in guarded_pairs(labels, ranks)}
        self.assertEqual(set(weights), {(0, 2), (0, 3), (1, 3), (2, 3)})
        self.assertAlmostEqual(weights[0, 2], .2/math.log2(2.5))
        self.assertAlmostEqual(weights[0, 3], 1/math.log2(2.5))
        self.assertNotIn((1, 2), weights)

    def test_all_tied_or_conflicting_teacher_equals_gold_control(self):
        x = torch.tensor([.7, .8], requires_grad=True)
        labels = [True, False]
        for raw in ([5, 5], [2, 3]):
            y = pilot_objective(x, labels, descending_midranks(raw))
            base = pilot_objective(x, labels, None)
            torch.testing.assert_close(y, base)
            torch.testing.assert_close(torch.autograd.grad(y, x), torch.autograd.grad(base, x))

    def test_invalid_teacher_values_fail_closed(self):
        for raw in ([], [1, float('nan')], [False, 1], ['80']):
            with self.assertRaises(ValueError):
                descending_midranks(raw)

    def test_replay_matches_full_graph_for_both_teachers_and_control(self):
        rr = SimpleNamespace(model=SimpleNamespace(device=torch.device('cpu')))
        group = {'row': {'head': ['a', 'b', 'c'], 'gold': ['b']},
                 'ids': [[0, 0, 0, 0], [1], [2, 2]]}
        cfg = {'microbatch_tokens': 4, 'teacher_weight': .5, 'protection_weight': .25}
        for ranks in (None, [2, 0, 1], descending_midranks([55, 95, 55])):
            scores = torch.nn.Parameter(torch.tensor([.3, -.4, 1.8]))
            def logits(rr, ids):
                return scores[[seq[0] for seq in ids]]
            full = pilot_objective(scores, [False, True, False], ranks) / 4
            expected, = torch.autograd.grad(full, scores)
            with patch('train_pointwise_pilot.logits', logits), patch('run_head_distillation.logits', logits):
                replay_update(rr, group, cfg, ranks, 4)
            torch.testing.assert_close(scores.grad, expected, atol=1e-7, rtol=0)


if __name__ == '__main__':
    unittest.main()
