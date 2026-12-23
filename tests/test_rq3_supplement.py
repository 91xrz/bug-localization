"""CPU tests of fixed-admission, coefficient deletion, and control isolation."""
import unittest
from unittest.mock import patch

from hyrer.single.infer import MAIN, CONTROLS, ARMS, allowed
from hyrer.single.replay import METRICS
from hyrer.single.rq3_records import combinations, reweight, add_means
from hyrer.single.rq3_grid import validation_grid
from hyrer.single.rq3_figure import shade
from hyrer.single.rq3_width import validate


class SupplementTests(unittest.TestCase):
    def test_unscaled_does_not_expand_original_grid(self):
        self.assertEqual(len(ARMS),6)
        self.assertEqual(len(CONTROLS),2)
        for model in CONTROLS:
            self.assertTrue(allowed('S3','test',model))
            for split in ('train','validation','ghrb'):
                self.assertFalse(allowed('S3',split,model))
            self.assertFalse(allowed('S2','test',model))

    def test_seven_formulas_constant_membership(self):
        order = list(range(10,0,-1))+[0]
        model = dict(order=order,z=[8.]*11,u=[1.,0.,1.,0.,1.,0.,1.,0.,1.,2.])
        prior = [1.,.25,.25,.25,.25,.25,.25,.25,.25,.25,0.]
        model['full'] = reweight(order,model['z'],model['u'],prior,wz=.75,wu=.25,wp=4,h=10)
        ranks = combinations(dict(models={MAIN:model},prior=prior,position=1))
        self.assertEqual(len(ranks),7)
        self.assertEqual(ranks['M'],list(range(1,11))+[0])
        self.assertEqual(ranks['Joint'][:4],[1,10,8,6])
        self.assertEqual(ranks['NoMax'][:4],[1,8,6,4])
        self.assertEqual(ranks['NoMax'][-2:], [10,0])
        self.assertTrue(all(v[-1]==0 and sorted(v)==list(range(11)) for v in ranks.values()))

    def test_unchanged_joint_coefficient_ties_and_short_lists(self):
        z = [3.,2.,1.]
        u = [11.,3.,-4.]
        prior = [1.,.5,0.]
        self.assertEqual(reweight([2,1,0],z,u,prior,wz=0,wu=.25,wp=4,h=50),[0,2,1])
        self.assertEqual(reweight([2,1,0],z,u[:1],prior,wz=.75,wu=.25,wp=4,h=1),[2,1,0])
        with self.assertRaises(ValueError):
            reweight([2,1,0],z,u[:1],prior,wz=.75,wu=.25,wp=4,h=2)

    def test_means_are_paired_by_report(self):
        metrics = {f'{prefix}E1-{seed}':dict.fromkeys(METRICS,v) for prefix in ('','Max-')
                   for seed,v in [(20261203,[1.,.2]),(20261204,[0.,.4])]}
        add_means(metrics,['E1'])
        self.assertAlmostEqual(metrics['Max-E1-mean']['MAP@10'][1],.3)
        self.assertEqual(metrics['E1-mean']['MAP@10'][0],.5)

    def test_grid_rejects_test_reports(self):
        with patch('hyrer.single.rq3_grid.csv_rows',return_value=[]):
            with self.assertRaises(ValueError):
                validation_grid([{}]*1294)
        self.assertNotEqual(shade(0.),shade(1.))

    def test_joint_extension_does_not_change_existing_scores(self):
        ref = dict(dataset_row=1,repository='test',issue_id=3,before_fix_sha='b',
                   query_sha256='q',snapshot_sha256='source')
        order = list(range(11))
        item = dict(identity=ref,context='verified',source='old',order=order,
                    u=dict.fromkeys(order,1.),probe=dict.fromkeys(order[:5],2.),
                    peak_reserved=2,peak_allocated=1,timing={'h5':.1,'11-20':.1,'21-50':0.})
        pred = dict(order=order,u=dict.fromkeys(order[:10],1.))
        validate(item,ref,'verified','old',pred)
        item['u'][0]=2.
        with self.assertRaises(ValueError):
            validate(item,ref,'verified','old',pred)
