"""The supplement must preserve single-route, seed and report pairing boundaries."""
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hyrer.single import sensitivity_plan as plan
from hyrer.single.sensitivity_queue import available_device, destination, jobs, ready
from hyrer.single.supervision import lock
from hyrer.single.sensitivity_report import aggregate
from hyrer.single.sensitivity_verify import ALTERNATE, reconstruct, SCORES


class SingleSensitivityTests(unittest.TestCase):
    def test_four_axes_share_one_reference(self):
        plan.validate_plan()
        self.assertEqual(len(plan.POINTS), 14)
        self.assertEqual(len(plan.RUNS), 10)
        for name, point in plan.POINTS.items():
            changed = [k for k in point if point[k] != plan.REFERENCE[k]]
            self.assertEqual(changed, [] if name == 'reference' else [name.split('_')[0]])
        for key, value in [('split','test'), ('allow_selection',True), ('objective','kd')]:
            with patch.dict(plan.PLAN, {key:value}), self.assertRaises(ValueError):
                plan.validate_plan()

    def test_training_changes_only_the_treatment(self):
        base = dict(seed=20261203, epochs=3, learning_rate=5e-5, rank=8, alpha=16, eta=.125,
                    objective='mixed', mode='single_route', pair_seed=20261203, scale=4.99)
        with patch.object(plan, 'read_json', return_value=base):
            for seed in plan.SEEDS:
                for run in plan.RUNS:
                    values = plan.POINTS[run]
                    self.assertEqual(plan.training_protocol(run, seed),
                                     dict(base, seed=seed, epochs=5 if run=='reference' else 3,
                                          learning_rate=values['lr'], eta=values['eta'], rank=values['rank'],
                                          alpha=2*values['rank']))
            with self.assertRaises(ValueError):
                plan.training_protocol('epoch_1', 20261205)

    def test_original_folders_are_read_only_and_third_seed_is_new(self):
        tasks = list(jobs())
        self.assertEqual(len(tasks), 71)
        self.assertEqual(len({destination(*j) for j in tasks}), 71)
        self.assertTrue(all(destination(*j).is_relative_to(plan.CACHE) for j in tasks))
        required = {(k,s) for k in plan.POINTS for s in plan.SEEDS}
        self.assertEqual(required - {(k,s) for action,k,s in tasks if action=='eval'},
                         {('reference',20261203)})
        for seed in plan.SEEDS:
            for name, point in plan.POINTS.items():
                path = plan.checkpoint(name, seed)
                self.assertEqual(path.name, f"epoch{point['epoch']}")
                reused = name in ('reference','epoch_1','epoch_2') and seed in plan.EXISTING
                self.assertEqual(path.is_relative_to(plan.ORIGINAL), reused)
                if not reused:
                    self.assertEqual(path.parent, plan.run_folder(plan.run_for(name), seed))
        with self.assertRaises(ValueError):
            plan.original(20261205)

    def test_queue_does_not_claim_busy_workers_or_idle_devices_with_little_memory(self):
        with TemporaryDirectory() as root, patch.object(plan, 'CACHE', Path(root)):
            job = ('train', 'rank_16', 20261204)
            with lock(destination(*job)):
                self.assertFalse(ready(*job))
                self.assertTrue(ready('train', 'rank_16', 20261205))
            self.assertTrue(ready(*job))
            self.assertFalse(ready('eval', 'rank_16', 20261204))
        with patch('hyrer.single.sensitivity_queue.subprocess.check_output',
                   side_effect=['22000, 2','11000, 0','22000, 90']):
            self.assertTrue(available_device(0))
            self.assertFalse(available_device(0))
            self.assertFalse(available_device(0))

    def test_max_ties_and_fusion_ties_preserve_previous_order(self):
        # A and B tie in Max. C subsequently ties B on the fused score.
        m = reconstruct(['a','b','c'], [0.,0.,.25], [1,0,2,1], [0.,3.,2.,3.], [-1.,1.,0.], {'b','x'})
        self.assertEqual(m['Max_MAP@10'], .25)
        self.assertEqual(m['MAP@10'], .5)
        self.assertEqual(m['Recall@10'], .5)
        self.assertEqual(m['Top1'], 1)

    def test_fusion_replay_reorders_the_same_max_head(self):
        inputs = (['a','b'], [0.,1.], [0,1], [4.,0.], [0.,0.], {'a'})
        before, after = reconstruct(*inputs), reconstruct(*inputs, fusion=ALTERNATE)
        self.assertEqual((before['MAP@10'],after['MAP@10']),(.5,1.))
        for k in ('Top10','Recall@10','Max_MAP@10'):
            self.assertEqual(before[k],after[k])

    def test_head_is_per_model_and_tail_cannot_enter(self):
        paths = [str(i) for i in range(11)]
        p = [0.]*10+[1.]
        scores = [1.]*11
        a = reconstruct(paths,p,list(range(11)),scores,[0.]*10,{'10'})
        scores[-1] = 2.
        b = reconstruct(paths,p,list(range(11)),scores,[0.]*10,{'10'})
        self.assertEqual((a['Top10'],b['Top1']), (0,1))
        for chunks, joint in [(scores,[0.]*9), ([math.nan]*11,[0.]*10), (scores[1:],[0.]*10)]:
            with self.assertRaises(ValueError):
                reconstruct(paths,p,list(range(11)),chunks,joint,{'10'})

    def test_seed_averages_and_order(self):
        rows = [dict(setting='reference',seed=s,alpha=16,trainable=1146880,mean_loss=.1,
                     **dict.fromkeys(SCORES,v)) for s,v in zip(plan.SEEDS,[.6,.7,.8],strict=True)]
        data = aggregate('reference', rows)
        self.assertAlmostEqual(data['MAP@10'], .7)
        self.assertAlmostEqual(data['MAP_first_two'], .65)
        self.assertAlmostEqual(data['MAP_sd'], .1)
        for bad in (rows[:2], rows[::-1], rows[:2]+rows[1:2]):
            with self.assertRaises(ValueError):
                aggregate('reference', bad)


if __name__ == '__main__':
    unittest.main()
