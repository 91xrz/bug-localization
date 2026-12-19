import copy
from types import SimpleNamespace
import unittest

from hyrer.pipeline import prepare_abc, validate_c
from hyrer.reranking.inference import predict, replay, fuse_scores, score_texts
from hyrer.reranking.fusion import fuse


def sample():
    scores={'lib.py':[['a',.8,.1],['b',.2,.6],['c',.2,.5],['d',.1,.3]],
            'core.py':[['e',.6,.8]],'tests/test_lib.py':[['t',.95,.99]]}
    docs=[dict(file_path=p,chunk_id=k,embedding_text=k) for p in scores for k,*_ in scores[p]]
    return dict(report='Test the library',query='Test the library',status='ok',scores=scores,
                symbols={'lib.py':[],'core.py':[]},documents=docs[::-1])


class PipelineTests(unittest.TestCase):
    def test_reconstructs_frozen_candidate_and_evidence_policy(self):
        got=prepare_abc(sample())
        self.assertEqual(got['A'],['tests/test_lib.py','lib.py','core.py'])
        self.assertEqual(got['B'],['core.py','lib.py'])
        self.assertEqual(got['paths'],['core.py','lib.py'])
        self.assertEqual([d['chunk_id'] for d in got['documents']],list('eabc'))
        self.assertEqual(got['prior']['core.py'],.5)
        self.assertAlmostEqual(got['prior']['lib.py'],.5*(.8-.6)/(.95-.6))

    def test_upstream_failure_is_empty_without_loading_a_model(self):
        source=dict(status='failed',scores={'p.py':[['x',.8]]},documents=[])
        got=prepare_abc(source)
        self.assertEqual(got['A'],['p.py'])
        result=predict(None,got,{},dict(head=10,joint_weight=.25,prior_weight=4.))
        self.assertEqual(result['ranking'],[])
        self.assertTrue(replay(got,result)['replay_verified'])

    def test_missing_mismatched_nonfinite_evidence_is_rejected(self):
        for kind in ('missing','wrong_file','duplicate','nan','absent_view'):
            source=sample()
            if kind=='missing':source['documents'].pop()
            elif kind=='wrong_file':source['documents'][-1]['file_path']='core.py'
            elif kind=='duplicate':source['documents'].append(source['documents'][0])
            elif kind=='nan':source['scores']['lib.py'][0][1]=float('nan')
            else:source['scores']['lib.py'][0].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):prepare_abc(source)

    def test_head_fusion_preserves_membership_tail_and_ties(self):
        order=[f'f{i}.py' for i in range(20)]
        z=dict.fromkeys(order,1.);u=dict.fromkeys(order[:10],2.);prior=dict.fromkeys(order,.5)
        self.assertEqual(fuse_scores(order,z,u,prior),order)
        self.assertEqual(fuse_scores(order,z,u,prior),fuse(order,z,u,prior))
        u[order[8]]=100.
        actual=fuse_scores(order,z,u,prior)
        self.assertEqual(actual[0],order[8])
        self.assertEqual(actual[10:],order[10:])
        with self.assertRaises(ValueError):fuse_scores(order,z,u,prior,head=20)

    def test_stable_length_batches_are_restored_to_input_order(self):
        calls=[]
        def score(query,texts):
            calls.append(texts)
            return [{'score':float(ord(t[0]))} for t in texts]
        result=score_texts(SimpleNamespace(score=score),'query',['bbb','a','cc','d'])
        self.assertEqual(calls,[['a','d','cc','bbb']])
        self.assertEqual(result,[98.,97.,99.,100.])

    def test_score_replay_rejects_a_changed_saved_ranking(self):
        inp=prepare_abc(sample())
        cfg=dict(batch_size=16,max_tokens=1536,joint_batch_size=8,joint_max_tokens=4096)
        rr=SimpleNamespace(config={},score=lambda q,docs:[{'score':float(len(d))} for d in docs])
        rec=predict(rr,inp,cfg,dict(head=10,joint_weight=.25,prior_weight=4.))
        self.assertTrue(replay(inp,rec)['replay_verified'])
        changed=copy.deepcopy(rec);changed['ranking'].reverse()
        with self.assertRaises(ValueError):replay(inp,changed)

    def test_default_input_rejects_test_paths_and_invalid_priors(self):
        inp=prepare_abc(sample())
        for change in (dict(paths=['test_foo.py']),dict(prior={'core.py':2.,'lib.py':0.}),dict(query='')):
            with self.assertRaises(ValueError):validate_c(dict(inp,**change))
