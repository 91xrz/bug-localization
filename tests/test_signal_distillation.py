import sys
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from bug_localization.head_distillation import objective
from bug_localization.signal_distillation import mine_focus, loss_terms, focus_term, screening_gate


class SignalDistillationTests(unittest.TestCase):
    def test_hard_pairs_use_gold_and_base_scores_only(self):
        mining = mine_focus([True, False, False, True, False], [0., 2., -3., .5, .1], 1)
        self.assertEqual(mining['pairs'], [[0, 1], [3, 1]])
        self.assertEqual(mining['report_weight'], 2.)
        self.assertFalse(mine_focus([True, False], [5., 0.])['pairs'])

    def test_rank_arm_exactly_matches_old_objective_and_gradient(self):
        scores = torch.tensor([.3, 1.1, -.4, .7], requires_grad=True)
        y, rank = [True, False, False, True], [1, 0, 3, 2]
        mining = mine_focus(y, scores.detach().tolist())
        reference = objective(scores, y, rank, 'distill_guarded')
        actual = sum(loss_terms(scores, y, rank, mining, 'rank_teacher').values())
        self.assertTrue(torch.allclose(actual, reference, atol=1e-7, rtol=0))
        a, = torch.autograd.grad(actual, scores, retain_graph=True)
        b, = torch.autograd.grad(reference, scores)
        self.assertTrue(torch.allclose(a, b, atol=1e-7, rtol=0))

    def test_teacher_cannot_reinforce_wrong_gold_relation(self):
        x = torch.tensor([0., 1.], requires_grad=True)
        mining = mine_focus([True, False], [0., 1.])
        loss = focus_term(x, [True, False], [1, 0], mining, True)
        self.assertEqual(loss.item(), 0.)
        gradient, = torch.autograd.grad(loss, x)
        self.assertTrue(torch.equal(gradient, torch.zeros_like(x)))

    def test_focused_pairs_push_positive_above_hard_negatives(self):
        x = torch.tensor([0., 2., 1., -4.], requires_grad=True)
        y = [True, False, False, False]
        mining = mine_focus(y, x.detach().tolist())
        loss = focus_term(x, y, [0, 2, 1, 3], mining, True)
        gradient, = torch.autograd.grad(loss, x)
        self.assertLess(gradient[0].item(), 0.)
        self.assertGreater(gradient[1].item(), 0.)
        self.assertGreater(gradient[2].item(), 0.)
        self.assertEqual(gradient[3].item(), 0.)

    def test_shared_protection_and_zero_auxiliary_control(self):
        x = torch.tensor([0., 1., -1.])
        y, ranks = [True, False, False], [0, 1, 2]
        mining = mine_focus(y, x.tolist())
        terms = [loss_terms(x, y, ranks, mining, arm, teacher_weight=0)
                 for arm in ('gold_control', 'rank_teacher', 'focus_gold', 'focus_teacher')]
        self.assertTrue(all(torch.equal(sum(t.values()), sum(terms[0].values())) for t in terms))

    def test_teacher_order_can_change_signal_without_changing_mined_pairs(self):
        x = torch.tensor([0., 2., 1.], requires_grad=True)
        y = [True, False, False]
        mining = mine_focus(y, x.detach().tolist())
        a = focus_term(x, y, [0, 1, 2], mining, True)
        b = focus_term(x, y, [0, 2, 1], mining, True)
        self.assertNotEqual(a.item(), b.item())
        self.assertEqual(mining['pairs'], [[0, 1], [0, 2]])

    def test_one_good_seed_cannot_hide_a_regression(self):
        cfg = {'gate_controls': ['gold_control'], 'minimum_mean_top1_gain': .005,
               'minimum_mean_map_gain': .003}
        fixed = {'gold_control': [{'Top1': .7, 'MAP@10': .7}, {'Top1': .7, 'MAP@10': .7}],
                 'focus_teacher': [{'Top1': .75, 'MAP@10': .75}, {'Top1': .69, 'MAP@10': .69}]}
        self.assertFalse(screening_gate(fixed, cfg)['passed'])
        fixed['focus_teacher'][1] = {'Top1': .71, 'MAP@10': .71}
        self.assertTrue(screening_gate(fixed, cfg)['passed'])

    def test_actual_replay_matches_full_objective_gradient(self):
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / 'scripts/experiments'))
        import run_4b_signal_study as training
        cfg = {'microbatch_tokens': 6, 'teacher_weight': .5, 'protection_weight': .25}
        group = {'row': {'head': ['a', 'b', 'c'], 'gold': ['a'], 'teacher_ranks': [0, 2, 1]},
                 'ids': [[0, 0], [1, 1, 1], [2, 2, 2, 2]]}
        for arm in ('gold_control', 'rank_teacher', 'focus_gold', 'focus_teacher'):
            scores = torch.nn.Parameter(torch.tensor([.3, 1.7, .5]))
            mining = mine_focus([True, False, False], scores.detach().tolist())
            loss = sum(loss_terms(scores, [True, False, False], [0, 2, 1], mining, arm).values()) / 4
            wanted, = torch.autograd.grad(loss, scores)
            def logits(rr, ids):
                return scores[[seq[0] for seq in ids]]
            rr = SimpleNamespace(model=SimpleNamespace(device=torch.device('cpu')))
            with patch.object(training, 'logits', logits), patch('run_head_distillation.logits', logits):
                training.update(rr, group, cfg, arm, mining, 4)
            self.assertTrue(torch.allclose(scores.grad, wanted, atol=1e-7, rtol=0))


if __name__ == '__main__':
    unittest.main()
