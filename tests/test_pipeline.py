import copy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.efficiency.single_a import measure
from hyrer.pipeline import prepare_abc, prepare_single_a, validate_c
from hyrer.reranking.evidence import file_packets, rerank_document_text
from hyrer.reranking.inference import predict, replay, fuse_scores, score_texts
from hyrer.reranking.fusion import fuse, select_pairs
from hyrer.retrieval.chunking import format_chunk_text, format_prefix
from hyrer.retrieval.prepare import collect_source_files, prepare_single_source, single_a_index
from hyrer.retrieval.vector import ExactCosineIndex, retrieve_exact


def sample():
    scores={'lib.py':[['a',.8,.1],['b',.2,.6],['c',.2,.5],['d',.1,.3]],
            'core.py':[['e',.6,.8]],'tests/test_lib.py':[['t',.95,.99]]}
    docs=[dict(file_path=p,chunk_id=k,embedding_text=k) for p in scores for k,*_ in scores[p]]
    return dict(report='Test the library',query='Test the library',status='ok',scores=scores,
                symbols={'lib.py':[],'core.py':[]},documents=docs[::-1])


def single_sample():
    raw = sample()
    scores = {p: [row[:2] for row in rows] for p, rows in raw['scores'].items()}
    docs = [dict(d, index_text=d['chunk_id'], rerank_text='S3 ' + d['chunk_id']) for d in raw['documents']]
    return dict(query=raw['query'], status='ok', retrieval_backend='local_exact_cosine',
                scores=scores, documents=docs)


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

    def test_select_pairs_handles_small_repositories_without_raising(self):
        self.assertEqual(select_pairs('id', ['a.py'], ['b.py']), [])
        self.assertEqual(select_pairs('id', ['a.py', 'b.py'], ['a.py', 'b.py']), [])
        self.assertEqual(select_pairs('id', ['a.py', 'b.py'], ['a.py']),
                         [dict(left='a.py', right='b.py', kind='high')])
        pairs = select_pairs('id', ['a.py', 'b.py', 'c.py', 'd.py'], ['a.py', 'b.py'])
        self.assertEqual(len(pairs), 4)
        self.assertEqual({(p['left'], p['right']) for p in pairs},
                         {('a.py', 'c.py'), ('a.py', 'd.py'), ('b.py', 'c.py'), ('b.py', 'd.py')})

    def test_prefix_modes_and_rerank_text_decoupling_preserve_joint_order(self):
        fields = {'path': 'pkg/cache.py', 'class': 'Cache', 'signature': 'def get(self, key):'}
        self.assertEqual(format_prefix(fields, 'S0'), '')
        self.assertEqual(format_prefix(fields, 'S1'), 'Path: pkg/cache.py')
        self.assertEqual(format_prefix(fields, 'S2'), 'Path: pkg/cache.py\nClass: Cache')
        self.assertEqual(format_prefix(fields, 'S3'),
                         'Path: pkg/cache.py\nClass: Cache\nSignature: def get(self, key):')
        self.assertEqual(format_chunk_text('', '   \n'), '<empty>')
        self.assertEqual(format_chunk_text('', 'return 1\n'), 'return 1\n')
        chunks_s0 = [
            dict(file_path='pkg/cache.py', chunk_id='span_2', index_text='body_2', rerank_text='S3_2'),
            dict(file_path='pkg/cache.py', chunk_id='span_1', index_text='body_1', rerank_text='S3_1'),
        ]
        chunks_s3 = [
            dict(file_path='pkg/cache.py', chunk_id='span_2', index_text='S3_2', rerank_text='S3_2'),
            dict(file_path='pkg/cache.py', chunk_id='span_1', index_text='S3_1', rerank_text='S3_1'),
        ]
        self.assertEqual(file_packets(chunks_s0), file_packets(chunks_s3))
        self.assertIn('[Code fragment 1]\nS3_1', file_packets(chunks_s0)[0]['document'])
        self.assertEqual(rerank_document_text(chunks_s0[0]), 'S3_2')
        seen_docs = []
        inp = dict(status='ok', mode='single_route', candidate_policy='single_A', query='bug',
                   retrieval_backend='local_exact_cosine',
                   paths=['pkg/cache.py'], prior={'pkg/cache.py': 0.0}, documents=chunks_s0)
        cfg = dict(batch_size=16, max_tokens=1536, joint_batch_size=8, joint_max_tokens=4096)
        rr = SimpleNamespace(config={}, score=lambda q, docs: (seen_docs.extend(docs) or [{'score': 1.0} for _ in docs]))
        rec = predict(rr, inp, cfg, dict(head=10, joint_weight=.25, prior_weight=4.))
        self.assertEqual(seen_docs[:2], ['S3_2', 'S3_1'])
        self.assertEqual(seen_docs[2], file_packets(chunks_s3)[0]['document'])
        self.assertTrue(replay(inp, rec)['replay_verified'])
        with self.assertRaises(ValueError):
            replay(inp, dict(rec, retrieval_backend='elasticsearch'))
        with self.assertRaises(ValueError):
            replay(dict(inp, documents=chunks_s3), rec)
        with self.assertRaises(ValueError):
            rerank_document_text(dict(embedding_text='body', prefix_mode='S0'))
        with self.assertRaises(ValueError):
            rerank_document_text(dict(embedding_text='body', index_text='body'))

    def test_single_route_assembly_exact_cosine_and_empty_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'src').mkdir()
            (root / 'tests').mkdir()
            (root / 'src/app.py').write_text('def run():\n    return 1\n', encoding='utf-8')
            (root / 'src/util.py').write_text('def helper():\n    return 2\n', encoding='utf-8')
            (root / 'tests/test_app.py').write_text('def test_run():\n    assert True\n', encoding='utf-8')
            settings = dict(extensions=['.py'], exclude_directories=['.git'], max_file_bytes=1024 * 1024)
            files, excluded = collect_source_files(root, settings, exclude_tests=True)
            self.assertEqual(sorted(files), ['src/app.py', 'src/util.py'])
            self.assertEqual(excluded, ['tests/test_app.py'])
        chunks = [
            dict(file_path='src/app.py', chunk_id='c1', start_line=1, end_line=2, embedding_text='app1'),
            dict(file_path='src/app.py', chunk_id='c2', start_line=3, end_line=4, embedding_text='app2'),
            dict(file_path='src/util.py', chunk_id='c3', start_line=1, end_line=2, embedding_text='util1'),
        ]
        inventory = [dict(file_path='src/app.py'), dict(file_path='src/util.py')]
        exact = retrieve_exact(inventory, chunks, [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]], [1.0, 0.0])
        self.assertEqual(exact['retrieval'], 'local_exact_cosine')
        self.assertEqual([r['file_path'] for r in exact['ranking']], ['src/app.py', 'src/util.py'])
        self.assertAlmostEqual(exact['chunk_scores'][0]['cosine_similarity'], 1.0)
        self.assertAlmostEqual(exact['chunk_scores'][1]['cosine_similarity'], 0.6)
        self.assertAlmostEqual(exact['chunk_scores'][2]['cosine_similarity'], 0.0)

        single = prepare_single_a(single_sample())
        self.assertEqual(single['retrieval_backend'], 'local_exact_cosine')
        self.assertEqual(single['paths'], ['lib.py', 'core.py'])
        self.assertNotIn('B', single)
        self.assertEqual(single['prior'], {'lib.py': 1.0, 'core.py': 0.0})
        self.assertEqual([d['chunk_id'] for d in single['documents']], ['a', 'b', 'c', 'e'])
        with self.assertRaises(ValueError):
            validate_c(dict(single, prior={'lib.py': 1.2, 'core.py': 0.0}))

        only_tests = dict(status='ok', query='Test only', retrieval_backend='local_exact_cosine',
                          scores={'tests/test_only.py': [['t1', 0.9]]}, documents=[])
        empty_inp = prepare_single_a(only_tests)
        self.assertEqual(empty_inp['paths'], [])
        self.assertEqual(empty_inp['empty_reason'], 'no_eligible_non_test_files')
        empty_pred = predict(None, empty_inp, {}, dict(head=10, joint_weight=.25, prior_weight=4.))
        self.assertEqual(empty_pred['ranking'], [])
        self.assertTrue(replay(empty_inp, empty_pred)['replay_verified'])

    def test_single_route_rejects_foreign_or_untagged_scores(self):
        src = single_sample()
        inp = prepare_single_a(src)
        for backend in (None, 'elasticsearch', 'elasticsearch_exact_cosine'):
            with self.subTest(backend=backend), self.assertRaises(ValueError):
                prepare_single_a(dict(src, retrieval_backend=backend))
            with self.assertRaises(ValueError):
                validate_c(dict(inp, retrieval_backend=backend))
            with self.assertRaises(ValueError):
                prepare_single_source('bug', '.', {'retrieval': dict(backend=backend)})
        with self.assertRaises(ValueError):
            prepare_single_a(sample())
        with self.assertRaises(ValueError):
            prepare_single_source('bug', '.', {'retrieval': dict(rerank_prefix_mode='S1')})

    def test_cosine_ties_survive_tail_rows_and_near_ties_keep_their_prior(self):
        # A BLAS matrix-vector product may accumulate the last row in a different order.
        v, q = np.random.default_rng(3).standard_normal((2, 1024)).astype(np.float32)
        v /= np.linalg.norm(v)
        q /= np.linalg.norm(q)
        docs = [dict(file_path='lib.py', chunk_id=c, start_line=1, end_line=1) for c in 'abc']
        result = retrieve_exact(docs[:1], docs, np.stack([v, v, v]), q)
        self.assertEqual(len({r['cosine_similarity'] for r in result['chunk_scores']}), 1)
        self.assertEqual(result['ranking'][0]['top_chunk_ids'], ['a', 'b', 'c'])
        src = single_sample()
        src['scores'] = {'lib.py': [['a', .5000000000000001]], 'core.py': [['e', .5]]}
        self.assertEqual(prepare_single_a(src)['prior'], {'lib.py': 1., 'core.py': 0.})
        src['scores']['lib.py'][0][1] = .5
        self.assertEqual(prepare_single_a(src)['paths'], ['core.py', 'lib.py'])
        self.assertEqual(set(prepare_single_a(src)['prior'].values()), {0.})
        for vector in ([0, 0], [1], [1, float('nan')]):
            with self.assertRaises(ValueError):
                ExactCosineIndex([[1, 0]]).score(vector)

    def test_preprocessing_and_live_timing_use_identical_evidence(self):
        class Embedder:
            tokenizer = None

            def __init__(self):
                self.encoded = []
                self.cache_flags = []

            def encode(self, texts):
                self.encoded.append(texts)
                return [[1., 0.], [0., 1.]]

            def query(self, report, *, use_cache=True):
                self.cache_flags.append(use_cache)
                return [0., 1.], dict(embedding_text='Instruct: test\nQuery: ' + report)

            def close(self):
                pass

        def chunks(path, text, route):
            return [dict(file_path=path, chunk_id=path, index_text=text,
                         embedding_text='stale', rerank_text='S3 ' + text)], []

        config = dict(retrieval=dict(extensions=['.py'], exclude_directories=[], max_file_bytes=1024, device='cpu'),
                      reranking=dict(batch_size=16, max_tokens=1536, joint_batch_size=8, joint_max_tokens=4096,
                                     device='cpu'), fusion=dict(head=10, joint_weight=.25, prior_weight=4.))
        embedder = Embedder()
        rr = SimpleNamespace(config={}, score=lambda q, docs: [{'score': 0.} for _ in docs])
        with (tempfile.TemporaryDirectory() as tmp,
              patch('hyrer.retrieval.prepare.LocalEmbedder', return_value=embedder),
              patch('hyrer.retrieval.prepare.ASTChunker.chunks', side_effect=chunks)):
            root = Path(tmp)
            (root / 'a.py').write_bytes(b'alpha')
            (root / 'b.py').write_bytes(b'beta')
            (root / 'test_bad.py').write_bytes(b'\xff')  # Exclude before decoding.
            prepared = prepare_single_a(prepare_single_source('bug', root, config))
            with single_a_index(root, config) as index:
                a = measure(index, 'bug', config)
                ac = measure(index, 'bug', config, rr)
        self.assertEqual(embedder.encoded, [['alpha', 'beta']] * 2)
        self.assertEqual(embedder.cache_flags, [True, False, False])
        for run in (a, ac):
            self.assertEqual(run['retrieval_backend'], prepared['retrieval_backend'])
            self.assertEqual(run['A'], prepared['paths'])
            self.assertEqual(run['prior'], prepared['prior'])
            self.assertEqual(run['chunk_ids'], [d['chunk_id'] for d in prepared['documents']])
        self.assertEqual(ac['ranking'], ['b.py', 'a.py'])
        self.assertEqual(set(ac['timings']), {'query_seconds', 'retrieval_seconds', 'max_seconds',
                                              'joint_seconds', 'fusion_seconds', 'total_seconds'})
