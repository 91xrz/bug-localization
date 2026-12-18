"""Loss algebra, gradient replay, budget and paired model selection."""
from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization import mixed_supervision as mixed
from bug_localization.shared_lora_training import objective
from control_shared_mixed import jobs
from train_shared_mixed import ARMS, SEEDS, CFG, spec, reused


class Loss(unittest.TestCase):
    def test_scale_from_train_residuals(self):
        self.assertAlmostEqual(mixed.training_scale([(10, 7), (3, 7)]), math.sqrt(12.5))
        for values in ([], [(0, 0)], [(math.inf, 0)], [(1., math.nan)]):
            with self.assertRaises(ValueError):
                mixed.training_scale(values)

    def test_filtered_loss_keeps_full_denominator_and_label_gradient(self):
        z = torch.tensor([1., 1.5, 0., -1.], requires_grad=True)
        pairs = [(0, 1, 1.), (0, 2, -3.), (0, 3, 0.)]
        label, kd = mixed.components(z, pairs, 2., True)
        label_all, kd_all = mixed.components(z, pairs, 2., False)
        self.assertTrue(torch.equal(label, label_all))
        self.assertTrue(torch.equal(label, objective(z, [(0, i) for i in (1, 2, 3)], 'label')))
        self.assertAlmostEqual(kd.item(), (1.5 / 2)**2 / 3)
        self.assertAlmostEqual(kd_all.item(), objective(z, pairs, 'kd').item() / 4)
        grad, = torch.autograd.grad(kd, z, retain_graph=True)
        self.assertEqual(grad.tolist(), [-.25, .25, 0., 0.])
        self.assertTrue((torch.autograd.grad(label, z)[0][1:] > 0).all())

    def test_all_conflicting_equivalent_to_label(self):
        z = torch.tensor([1., -1., 0.], requires_grad=True)
        l, k = mixed.components(z, [(0, 1, -3.), (0, 2, 0.)], 4.9, True)
        loss_label = F.softplus(z[1:] - z[0]).mean()
        self.assertEqual(k.item(), 0.)
        self.assertTrue(torch.equal(torch.autograd.grad(l + .5*k, z)[0],
                                    torch.autograd.grad(loss_label, z)[0]))

    def test_replay_matches_direct_gradient_with_max_tie(self):
        for filtered in (True, False):
            scores = torch.nn.Parameter(torch.tensor([1., 1., .5, -1., 2., 0.]))
            group = dict(file_chunks=[[0, 1], [2], [3, 4], [5]], ids=[[i] for i in range(6)],
                         pairs=[(0, 1, 1.), (0, 2, -2.), (0, 3, 0.)], role='kd')
            delta = scores[0] - scores[[2, 4, 5]]
            label = F.softplus(-delta).mean()
            kd = ((delta - torch.tensor([1., -2., 0.])) / 3.7).square()
            distill = (kd[0] / 3) if filtered else kd.mean()
            expected = label + .5*distill
            reference, = torch.autograd.grad(expected / 4, scores)
            def forward(_, ids):
                return scores[[row[0] for row in ids]]
            with patch.object(mixed, 'score_logits', forward):
                result = mixed.mixed_update(None, group, 2, 4, 3.7, .5, filtered)
            torch.testing.assert_close(scores.grad, reference)
            self.assertEqual(scores.grad[1].item(), 0)
            for actual, want in zip(result, (expected, label, distill), strict=True):
                self.assertAlmostEqual(actual, want.item(), places=6)

    def test_invalid_loss_settings(self):
        for scale in (0., -1., math.inf, math.nan):
            with self.assertRaises(ValueError):
                mixed.components(torch.tensor([1., 2.]), [(0, 1, 1.)], scale, False)
        with self.assertRaises(ValueError):
            mixed.mixed_update(None, {'role': 'label'}, 1, 1, 1., .5, False)


class Selection(unittest.TestCase):
    @staticmethod
    def setting(first, second, epoch=1, eta=.125, hits=3):
        return dict(lr=5e-5, eta=eta, epoch=epoch, per_seed=[
            dict(seed=seed, ap_sum=str(ap), top1_hits=hits)
            for seed, ap in zip(SEEDS, [first, second], strict=True)])

    def test_shared_setting_not_best_single_seed(self):
        spike = self.setting(10, 0)
        stable = self.setting(6, 6, epoch=2)
        self.assertEqual(mixed.best_setting([spike, stable], SEEDS), stable)
        for seeds in (SEEDS[:1], SEEDS[::-1], SEEDS[:1]*2):
            with self.assertRaises(ValueError):
                mixed.best_setting([stable], seeds)
        with self.assertRaises(ValueError):
            mixed.best_setting([dict(stable, per_seed=stable['per_seed'][:1])], SEEDS)

    def test_exact_ties(self):
        base = self.setting(1, 1)
        for worse in (dict(epoch=2), dict(eta=.5), dict(lr=1e-4)):
            self.assertEqual(mixed.best_setting([dict(base, **worse), base], SEEDS), base)
        more_hits = self.setting(1, 1, epoch=3, hits=4)
        better = self.setting(1, 1 + Fraction(1, 10**23))
        self.assertEqual(mixed.best_setting([base, more_hits], SEEDS), more_hits)
        self.assertEqual(mixed.best_setting([more_hits, better], SEEDS), better)

    def test_balanced_budget_and_reuse(self):
        planned = {(arm, seed, i) for arm in ARMS for seed in SEEDS for i in (0, 1)}
        previous = {t for t in planned if reused(spec(*t))}
        scheduled = [job for batch in jobs('train') for job in batch]
        self.assertEqual(len(scheduled), 10)
        self.assertEqual(planned - previous, set(scheduled))
        self.assertEqual(len(planned)*CFG['epochs'], 48)
        self.assertEqual(ARMS['E5']['grid'], ARMS['E6']['grid'])
        with self.assertRaises(ValueError):
            spec('E6', SEEDS[0], 2)


if __name__ == '__main__':
    unittest.main()
