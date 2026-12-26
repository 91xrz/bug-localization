"""Regression checks for the third test seed and preserved two-seed archive."""
import math
import unittest
from unittest.mock import patch

from hyrer.single import objectives_plan as plan
from hyrer.single.fit import fit, fit_registered
from hyrer.single.infer import allowed
from hyrer.single.objectives_eval import evaluate
from hyrer.single.objectives_report import reduce_seeds
from hyrer.single.objectives_train import fit_extra
from hyrer.single.objectives_verify import reconstruct


class ObjectiveReplicationTests(unittest.TestCase):
    def test_three_seeds_only_for_test_replication(self):
        plan.validate()
        self.assertEqual(len(plan.MODELS),11)
        self.assertEqual(len(set(plan.contrasts())),12)
        self.assertEqual(plan.contrasts()[-1], ('E5-mean','E3-mean'))
        for key,value in (('split','validation'),('epoch',4),('eta',.25),('allow_selection',True),
                          ('seeds',plan.SEEDS[:-1]),('mode','S2')):
            with patch.dict(plan.PLAN,{key:value}), self.assertRaises(ValueError):
                plan.validate()

    def test_original_seed_guard_and_output_isolation(self):
        for arm in plan.ARMS:
            name = f'{arm}-{plan.NEW}'
            self.assertFalse(allowed('S3','test',name))
            self.assertEqual(plan.prediction_dir(name), plan.CACHE/'predictions/S3/test'/name)
            self.assertEqual(plan.prediction_dir(arm+'-20261204'),
                             plan.ORIGINAL/'predictions/S3/test'/(arm+'-20261204'))
            with self.assertRaises(ValueError):
                fit(arm,plan.NEW)
            with self.assertRaises(ValueError):
                fit_registered(arm,plan.NEW,plan.ORIGINAL/'models'/name)
        self.assertEqual(plan.model_dir('E5',plan.NEW).name,'reference-20261205')
        for arm in ('E5','NoScale'):
            with self.assertRaises(ValueError):
                fit_extra(arm)
        with self.assertRaises(ValueError):
            plan.prediction_dir('NoScale-20261205')
        with self.assertRaises(ValueError):
            evaluate('E5',[1,1])

    def test_report_means_keep_one_observation_per_report(self):
        group = {f'{arm}-{s}':[{k:v for k in plan.FIELDS} for v in scores]
                 for arm in plan.ARMS for s,scores in zip(plan.SEEDS,[(1.,0.),(0.,1.),(1.,1.)],strict=True)}
        reduce_seeds(group)
        for name in plan.MEANS:
            self.assertEqual([r['MAP@10'] for r in group[name]], [2/3,2/3])
        group['E5-20261205'].pop()
        with self.assertRaises(ValueError):
            reduce_seeds(group)

    def test_joint_is_in_max_order_and_uncaptured_labels_stay_in_denominator(self):
        # b ranks ahead of a by Max. Only the frozen fusion's stronger prior promotes a.
        values = reconstruct(['a','b'],[.3,0],[0,0,1],[0.,.0,1.],[0.,0.],{'a','missing'})
        self.assertEqual(values['max']['MAP@10'],.25)
        self.assertEqual(values['current']['MAP@10'],.25)
        self.assertEqual(values['frozen']['MAP@10'],.5)
        self.assertEqual(values['current']['Recall@10'],.5)
        tied = reconstruct(['a','b'],[0.,0.],[0,1],[0.,0.],[0.,0.],{'a'})
        self.assertTrue(all(x['Top1']==1 for x in tied.values()))
        joint = reconstruct(['a','b'],[0.,0.],[0,1],[0.,1.],[0.,9.],{'a'})
        self.assertEqual((joint['max']['Top1'],joint['current']['Top1']),(0,1))

    def test_fusion_cannot_promote_eleventh_file(self):
        names = list(map(str,range(11)))
        metrics = reconstruct(names,[0.]*10+[1.],list(range(11)),[0.]*11,[0.]*10,{'10'})
        self.assertTrue(all(r['Top10']==0 and r['MAP@10']==0 for r in metrics.values()))
        for owners,chunks,joint in [([0],[1.],[2.,3.]),([0,1],[1.,math.nan],[2.,3.]),
                                     ([0,1],[1.,2.],[3.]),([0,0,0,0,1],[1.]*5,[2.,3.])]:
            with self.assertRaises(ValueError):
                reconstruct(['a','b'],[0.,0.],owners,chunks,joint,{'a'})
