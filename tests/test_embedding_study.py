"""Paired retrieval, input identity, and statistical regression tests, without GPU inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from hyrer.embedding_study import MODELS
from hyrer.embedding_study.corpus import decode_source
from hyrer.embedding_study.encode import prefix
from hyrer.embedding_study.evaluate import comparisons, labels, measure, tables, validate
from hyrer.embedding_study.rank import file_max, policies, vectors
from hyrer.single.common import save
from hyrer.single.vectors import matrix_file


class EmbeddingStudyTests(unittest.TestCase):
    def test_prefix_and_decoding(self):
        self.assertEqual(prefix('nomic', 'queries'), 'search_query: ')
        for part in ('source', 'tests'):
            self.assertEqual(prefix('nomic', part), 'search_document: ')
            self.assertEqual(prefix('codex', part), '')
        self.assertEqual(prefix('codex', 'queries'), '')
        text, encoding = decode_source(b'# coding: latin-1\nx="\xe9"')
        self.assertTrue(text.endswith('x="é"'))
        self.assertEqual(encoding, 'iso-8859-1')

    def test_chunk_max_and_tie_breaking(self):
        matrix = np.array([[1., 0.], [-1., 0.], [.6, .8], [0., 2.]])
        files = {'z.py': 'z', 'a.py': 'a', 'b.py': 'b'}
        docs = {'z': [1, 0], 'a': [0], 'b': [2]}
        scores = file_max(files, docs, matrix, [3., 0.])
        self.assertEqual(scores['z.py'], 1.)
        self.assertAlmostEqual(scores['b.py'], .6)
        result = policies(scores, {'tests/test_z.py': 1.})
        self.assertEqual(result['keep'], ['a.py', 'tests/test_z.py', 'z.py', 'b.py'])
        self.assertEqual(result['exclude'], ['a.py', 'z.py', 'b.py'])
        self.assertEqual(file_max({}, {}, matrix, [0., 1.]), {})

    def test_filter_before_cutoff_and_unreachable_labels(self):
        source = {f'src/{i}.py': -i for i in range(60)}
        tests = {f'tests/{i}.py': i+1 for i in range(55)}
        result = policies(source, tests)
        self.assertTrue(set(result['keep']) <= tests.keys())
        self.assertEqual(result['exclude'], list(source)[:50])
        metrics, hits = measure(result['exclude'], ['src/0.py', 'src/10.py', 'tests/1.py', 'missing'])
        self.assertEqual(hits, [1, 11])
        self.assertEqual(metrics['MAP@10'], .25)
        self.assertEqual(metrics['Recall@50'], .5)
        with self.assertRaises(ValueError):
            policies(source, {'src/0.py': 1.})

    def test_paired_order_and_complete_test_split(self):
        refs = list(labels())
        self.assertEqual(len(refs), 1294)
        row = dict(dataset_row=refs[0]['dataset_row'], source=2, tests=1)
        for model in MODELS:
            row[model+'_keep'] = ['test_a.py', 'a.py', 'b.py']
            row[model+'_exclude'] = ['a.py', 'b.py']
        validate(row)
        with self.assertRaises(ValueError):
            tables([row], refs[1:2])
        with self.assertRaises(ValueError):
            validate(dict(row, qwen_exclude=['b.py', 'a.py']))
        with self.assertRaises(ValueError):
            validate(dict(row, nomic_keep=['a.py', 'a.py', 'b.py']))

    def test_paired_filter_difference(self):
        ap = {m+'_'+p: np.zeros(4) for m in MODELS for p in ('keep', 'exclude')}
        ap['qwen_exclude'][:] = 1.
        ap['codex_exclude'][:] = .75
        ap['codex_keep'][:] = .5
        with patch('hyrer.embedding_study.evaluate.OPTIONS', dict(seed=123, repetitions=100)):
            rows = comparisons(ap, ['a', 'b', 'b', 'a'])
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r['p_raw'] <= r['p_holm'] <= 1 for r in rows))
        interaction = next(r for r in rows if r['scope'] == 'filter_gain' and
                           (r['left'], r['right']) == ('qwen', 'codex'))
        self.assertEqual(interaction['delta_pp'], 75.)
        self.assertEqual(interaction['wins'], 4)

    def test_wrong_or_damaged_vector_shard(self):
        with TemporaryDirectory() as tmp, patch('hyrer.embedding_study.rank.BASE', Path(tmp)), \
                patch('hyrer.embedding_study.rank.inputs', return_value=('abc', 2, None)):
            path = Path(tmp)/'qwen/queries'
            matrix = np.eye(2, 1024, dtype=np.float32)
            block = path/'000000.npy'
            part = dict(offset=0, count=2, sha256=matrix_file(block, matrix))
            meta = dict(inputs='abc', model='qwen', count=2, shards=[part], identity={})
            save(path/'complete.json', meta)
            np.testing.assert_array_equal(vectors('qwen', 'queries')[0], matrix)
            save(path/'complete.json', dict(meta, inputs='another-query'))
            with self.assertRaises(ValueError):
                vectors('qwen', 'queries')
            save(path/'complete.json', meta)
            matrix_file(block, matrix[::-1])
            with self.assertRaises(ValueError):
                vectors('qwen', 'queries')


if __name__ == '__main__':
    unittest.main()
