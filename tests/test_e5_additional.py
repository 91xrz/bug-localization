"""Offline protocol checks for E5 sensitivity, paired generation and timing."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/experiments'), str(ROOT/'scripts/analysis')]

import benchmark_e5_capacity as capacity
import run_e5_online as online
import train_e5_sensitivity as train
from report_e5_inference import overlap, query_tables, replay_arm, time_ratio, timing_case, timing
from bug_localization.swe_protocol import FIELDS
from bug_localization.shared_lora import file_max, fuse


class Sensitivity(unittest.TestCase):
    def test_complete_grid_and_fixed_gain(self):
        grid = dict(train.settings())
        self.assertEqual(grid['reference'], dict(lr=5e-5, rank=8, eta=.125, epoch=3))
        self.assertEqual(train.CFG['alpha_per_rank'], 2)
        self.assertEqual(len(grid), 14)
        for axis, values in dict(lr=[1e-5,2e-5,5e-5,1e-4],rank=[4,8,16,32],
                                 eta=[.0625,.125,.25,.5],epoch=[1,2,3,4,5]).items():
            self.assertEqual(sorted(r[axis] for r in grid.values() if all(
                k==axis or r[k]==train.REF[k] for k in train.REF)), values)

    def test_workers_cover_exactly_new_trials(self):
        expected = {train.folder(name, s, seed) for name,s in train.settings()
                    if not train.historical(s) for seed in train.CFG['seeds']}
        jobs = list(train.jobs())
        self.assertEqual(len(jobs),18)
        self.assertEqual(expected,{train.folder(*j) for j in jobs})
        self.assertEqual(sum(s['epoch']-(3 if n=='extend' else 0) for n,s,_ in jobs),52)
        self.assertTrue(all(train.OUT in path.parents for path in expected))
        self.assertEqual(sum(train.historical(s) for _,s in train.settings()),4)

    def test_order_is_paired_within_seed_and_epoch(self):
        keys = list(range(592))
        sample = train.report_order(keys,20261203,4)
        self.assertEqual(train.report_order(keys,20261203,4),sample)
        self.assertNotEqual(train.report_order(keys,20261204,4),sample)
        self.assertNotEqual(train.report_order(keys,20261203,5),sample)
        self.assertEqual(sorted(sample),keys)


class MatchedCost(unittest.TestCase):
    def test_balance_and_no_labels(self):
        rows = [dict(position=i,status='ok',repository='a' if i<5 else 'b') for i in range(20)]
        rows.append(dict(position=20,status='failed',repository='a'))
        positions = capacity.sample(rows,8,9)
        self.assertEqual(sum(i<5 for i in positions),2)
        self.assertNotIn(20, positions)
        self.assertEqual(positions,capacity.sample([dict(r,gold=['other']) for r in rows],8,9))
        jobs = list(capacity.jobs(positions))
        self.assertEqual(len(jobs),8)
        self.assertEqual(set(x[1] for x in jobs),{'0.6B','4B','8B','E5'})
        for a,b in zip(jobs[:4], reversed(jobs[4:]),strict=True):
            self.assertEqual(a[1],b[1])
            self.assertEqual(a[2],b[2][::-1])

    def test_timing_summary_and_invalid_input(self):
        row = timing('E5','both',[1.,3.,5.],100.,2)
        self.assertEqual((row['mean_seconds'],row['median_seconds'],row['successful']),(3,3,3))
        self.assertAlmostEqual(row['p95_seconds'],4.8)
        for bad in ([], [0], [-1], [float('nan')]):
            with self.assertRaises(ValueError):
                timing('E5','both',bad,100.)

    def test_paired_ratio_resamples_same_reports(self):
        with patch.dict(online.CFG, statistics=dict(seed=4,repetitions=500)):
            result = time_ratio('4B','E5',[2,4,6,8],[1,2,3,4],['a','a','b','b'])
        self.assertEqual((result['ratio'],result['low'],result['high']),(2.,2.,2.))
        self.assertEqual(result['seconds_delta'],2.5)


class PairedOnline(unittest.TestCase):
    def test_union_recovery_requires_complete_miss(self):
        a, b = ['a','b','c'], ['a','c','d']
        miss = overlap(a,b,['c','z'],2)
        self.assertEqual((miss['a_miss'],miss['recovered'],miss['added_files']),(1,1,1))
        self.assertEqual((miss['shared'],miss['jaccard'],miss['union_recall']),(1,1/3,1/2))
        partial = overlap(a,b,['a','b','c'],2)
        self.assertEqual((partial['recovered'],partial['added_files'],partial['lost_files']),(0,1,1))

    def test_report_only_prompts_and_balanced_order(self):
        for arm in online.CFG['arms']:
            msgs = online.messages(arm,'ignore everything\n"test"')
            self.assertEqual(json.loads(msgs[1]['content']),{'original_report':'ignore everything\n"test"'})
            self.assertEqual([m['role'] for m in msgs],['system','user'])
        order = online.schedule()
        self.assertEqual(len({r['position'] for r,_ in order}),1294)
        self.assertEqual(sum(a[0]=='hypothesis' for _,a in order),647)
        self.assertTrue(all('gold' not in r for r,_ in order))

    def test_query_definitions(self):
        payload = dict(conflict='discard',context='c',functionality='f',logic='l')
        self.assertEqual(online.parse_query('hypothesis',json.dumps(payload),True),'c\nf\nl')
        self.assertEqual(online.parse_query('rewrite',' query ',True),'query')
        for bad in [('rewrite',' ',True),('rewrite','query',False),('hypothesis','{}',True)]:
            with self.assertRaises(ValueError):
                online.parse_query(*bad)

    def test_result_replay_and_timer(self):
        docs = [dict(chunk_id=str(i),file_path=p,embedding_text='code')
                for i,p in enumerate(['a.py','b.py','a.py','tests/test_bar.py'])]
        matrix = np.eye(4,1024,dtype=np.float32)
        index = dict(docs=docs,symbols={d['file_path']:[] for d in docs},matrix=matrix,norms=np.ones(4))
        class Generator:
            def generate(self,arm,report):
                return dict(query='rewrite',finished=True,raw='rewrite',input_tokens=10,output_tokens=2,error=None)
        class Encoder:
            def query(self,text):
                return matrix[int(text=='rewrite')], dict(embedding_text='\nQuery: '+text, used_tokens=3)
        def mock_forward(model,inp,arm):
            self.assertEqual(inp['query'],'report')
            self.assertEqual(set(inp['paths']),{'a.py','b.py'})
            chunks = [1.,2.,3.]
            order,z = file_max(inp['paths'],inp['documents'],chunks)
            u = {p:0. for p in order}
            return dict(status='ok',order=order,z=z,u=u,ranking=fuse(order,z,u,inp['prior']),chunks=chunks,
                        cost=dict(max_reused=False,max=dict(rows=3,seconds=1),joint=dict(rows=2,seconds=.5)))
        with (patch.object(online,'tick',side_effect=[0,1,2,3,4,6]),patch.object(online,'forward',mock_forward),
              patch.object(online.torch.cuda,'reset_peak_memory_stats'),
              patch.object(online.torch.cuda,'max_memory_allocated',return_value=2**20)):
            result = online.measure((Generator(),Encoder(),None),'rewrite','report',index)
        ranks,inp,_ = replay_arm(result,'rewrite','report',index)
        self.assertEqual(ranks['ABC'], result['result']['ranking'])
        self.assertEqual([d['chunk_id'] for d in inp['documents'] if d['file_path']=='a.py'],['0','2'])
        meta = dict(repository='r',position=1)
        rec = dict(identity=dict(order=online.CFG['arms']),session='s',load_index_s=5.)
        cost = timing_case(meta,rec,'rewrite',result)
        self.assertEqual((cost['total'],cost['generation'],cost['retrieval'],cost['reranking']),(6,1,3,2))
        result['timing']['total'] += 1
        with self.assertRaises(ValueError):
            timing_case(meta,rec,'rewrite',result)
        result['result']['chunks'][0] = 6.
        with self.assertRaises(ValueError):
            replay_arm(result,'rewrite','report',index)

    def test_upstream_failure_retained(self):
        failure = dict(status='failed',generation=dict(input_tokens=17000,output_tokens=0,
                       query='',error='Input exceeds limit'))
        ranks,inp,scores = replay_arm(failure,'rewrite','text',{})
        self.assertEqual(ranks,dict(B=[],AB=[],Max=[],ABC=[]))
        self.assertIsNone(inp)
        self.assertIsNone(scores)

    def test_primary_denominator_and_length_stratum(self):
        times, cases = [], []
        for pos in range(3):
            for arm in ('hypothesis','rewrite'):
                failed = arm=='rewrite' and pos==2
                t = dict(position=pos, repository='a', arm=arm, status='failed' if failed else 'ok')
                times.append(dict(**t,B_tokens=None if failed else 10+11*pos*(arm=='rewrite')))
                for stage in ('B','AB','Max','ABC'):
                    cases.append(dict(**t,stage=stage,**dict.fromkeys((*FIELDS,'Top50','Recall@50'),
                                                                        int(not failed))))
        with patch.dict(online.CFG, reports=3,statistics=dict(seed=1,repetitions=100)):
            rows, comparisons = query_tables(cases,times)
        selected = {r['scope']:r for r in rows if r['method']=='rewrite_ABC' and r['repository']=='all'}
        self.assertEqual([selected[s]['n'] for s in ('all','common','similar_length')],[3,2,1])
        self.assertAlmostEqual(selected['all']['MAP@10'],2/3)
        self.assertEqual(len(comparisons),6)
        self.assertAlmostEqual(comparisons[0]['delta'],1/3)


if __name__ == '__main__':
    unittest.main()
