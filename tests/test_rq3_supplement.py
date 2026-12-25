"""CPU tests of fixed-admission, coefficient deletion, and control isolation."""
import unittest
from unittest.mock import patch

from hyrer.single.infer import MAIN, CONTROLS, ARMS, allowed
from hyrer.single.replay import METRICS
from hyrer.single.rq3_records import combinations, reweight, add_means
from hyrer.single.rq3_grid import validation_grid
from hyrer.single.rq3_figure import shade
from hyrer.single.rq3_width import validate
from hyrer.single.rq3_width_results import variants, gold_ranks
from hyrer.single.rq3_stats import extra_pairs
from hyrer.single.rq3_teacher import teacher_scores
from hyrer.single.rq3_padding import batches, diagnostics
from hyrer.single.rq3_verify import rank, train_order


class SupplementTests(unittest.TestCase):
    def test_teacher_ties_use_retrieval_order_and_full_uses_its_own_head(self):
        ref = dict(position='2', dataset_row='1', input_sha256='same')
        files = {
            'cached-orders': [dict(ref, A='["a","b","c"]')],
            'joint-scores': [dict(ref, A_indices='[2,3,1]', p='[0.5,0,1]')],
            'teacher-cases': [dict(ref, z_in_A_order='[0,1,1]', u_in_Max_order='[0,0,0]',
                                   Max_AP='0.5', Full_AP='0.25')],
        }
        # Max is b,c,a. The prior moves a to first. The missing repair stays in the denominator.
        gold = {2: {'b', 'missing'}}
        published = {2: [.25, .5, 0, 1, 1, .5, 1, .5]}
        with patch('hyrer.single.rq3_teacher.rows', side_effect=files.__getitem__):
            self.assertEqual(list(teacher_scores([ref], gold, published)), [(.5, .25)])
            files['teacher-cases'][0]['Max_AP'] = '0.25'
            with self.assertRaises(ValueError):
                list(teacher_scores([ref], gold, published))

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

    def test_only_admitted_files_can_move_for_each_width(self):
        model = dict(order=list(range(25)),z=[0.]*25)
        prior = [0.]*25
        prior[11] = 1
        u = [0.]*25
        u[6],u[17],u[23]=10.,30.,50.
        ranks = dict(variants(model,prior,u,[5,10,20,50]))
        self.assertEqual([ranks[k][0] for k in ('H5','Full','H20','H50')],[0,6,17,23])
        self.assertEqual([ranks[k][0] for k in ('H5-NoJoint','NoJoint','H20-NoJoint','H50-NoJoint')],
                         [0,0,11,11])
        self.assertEqual(ranks['H20'][20:],model['order'][20:])
        self.assertEqual(ranks['H5'],model['order'])

    def test_no_repeated_h10_or_mismatched_seed_contrasts(self):
        components = extra_pairs('components')
        objectives = extra_pairs('objectives')
        self.assertEqual(len(set(components)),8)
        self.assertEqual(len(set(objectives)),15)
        self.assertNotIn(('Full','NoJoint'),components)
        self.assertIn(('Max-E1-mean','Max-0.6B'),objectives)
        self.assertIn(('Max-E5-20261203','Max-NoScale-20261203'),objectives)
        self.assertIn(('E5-mean','NoScale-mean'),objectives)

    def test_timing_probe_reconstructs_original_and_short_batches(self):
        chars = [2,3,4,1,6,5,8,7,10,9]
        tokens = [50,60,50,60,70,50,80,40,90,50]
        self.assertEqual(batches(chars,tokens,5)[4],([4],1,70))
        self.assertEqual(batches(chars,tokens,10)[4],([5,4,7,6],4,80))
        details,stats = diagnostics([dict(position=1,characters=chars,tokens=tokens)],
                                    [dict(position=1,u=[0.]*10,probe_5=[0.,0.,0.,0.,.125])])
        self.assertEqual(details[0]['group'],['same_batch']*4+['different_shape'])
        self.assertEqual(sum(r['changed_files'] for r in stats),1)
        self.assertEqual(max(r['max_abs'] for r in stats),.125)

    def test_rank_maps_priors_to_each_models_max_order(self):
        z,u,p = [10,8,6],[1,2,7],[1.,.2,.8]
        order = [1,2,0]
        public = rank([j+1 for j in order],z,u,[p[j] for j in order],(.75,.25,4.),2)
        expected = reweight(order,z,u,p,wz=.75,wu=.25,wp=4,h=2)
        self.assertEqual(public,[3,2,1])
        self.assertEqual(public,[j+1 for j in expected])

    def test_missing_gold_remains_in_inspection_table(self):
        r = dict(position=10,dataset_row=9,repository='a',issue_id=3,
                 pool=['a.py','b.py'],gold=['b.py','tests/test_a.py'])
        item, = gold_ranks([r],dict(Max=[[0,1]],Full=[[1,0]]))
        self.assertEqual(item['Max'],[2,None])
        self.assertEqual(item['Full'],[1,None])
        self.assertEqual(item['gold'],r['gold'])

    def test_training_order_digest_is_repeatable_and_seed_specific(self):
        keys = [str(j) for j in range(20)]
        digest = train_order(keys,20261203,1)
        self.assertEqual(digest,train_order(keys,20261203,1))
        self.assertNotEqual(digest,train_order(keys,20261203,2))
        self.assertNotEqual(digest,train_order(keys,20261204,1))
        self.assertEqual(keys,[str(j) for j in range(20)])
