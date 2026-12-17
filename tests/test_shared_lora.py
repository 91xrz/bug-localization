import copy
from fractions import Fraction
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization import shared_lora_training as train
from bug_localization.shared_lora import best_trial, exact_ap, file_max, fuse, select_pairs
import evaluate_shared_lora as evaluation
import run_shared_lora as run
from prepare_shared_lora import split_rows


class Sampling(unittest.TestCase):
    def test_labels_and_base_rank_only(self):
        order = [str(i) for i in range(1, 51)]
        gold = ['48', '50']
        pairs = select_pairs('id', order, gold)
        self.assertEqual(pairs, select_pairs('id', order, list(reversed(gold))))
        self.assertEqual([p['right'] for p in pairs[:10]], '1 2 3 4 5 6 10 11 9 12'.split())
        self.assertEqual(len({p['right'] for p in pairs}), 12)
        self.assertEqual({p['left'] for p in pairs}, set(gold))
        self.assertNotIn('48', {p['right'] for p in pairs})

    def test_short_coverage_and_missing(self):
        self.assertEqual(select_pairs('id', ['a'], ['z']), [])
        pairs = select_pairs('id', list('abcdefgh'), list('abcdef'))
        self.assertEqual(len({(p['left'], p['right']) for p in pairs}), 12)
        self.assertEqual(set(p['right'] for p in pairs), {'g', 'h'})
        with self.assertRaises(ValueError):
            select_pairs('id', ['a', 'b'], ['a'])
        with self.assertRaises(ValueError):
            select_pairs('id', ['a', 'a'], ['a'])

    def test_exact_selection_and_ties(self):
        t = dict(epoch=1, seed=20261203, learning_rate=2e-5, top1_hits=123, ap_sum='50')
        for worse in (dict(epoch=2), dict(learning_rate=5e-5), dict(seed=20261204), dict(top1_hits=122)):
            self.assertEqual(best_trial([dict(t, **worse), t]), t)
        higher = dict(t, ap_sum=str(Fraction(50) + Fraction(1, 10**23)), top1_hits=100)
        self.assertEqual(best_trial([t, higher]), higher)
        self.assertEqual(exact_ap(['a', 'c', 'b'], ['a', 'b', 'missing']), Fraction(5, 9))


class Training(unittest.TestCase):
    def test_uniform_inputs_signed_targets(self):
        inp = dict(paths=['a', 'b', 'unused'], status='ok', query='Q', documents=[
            dict(file_path=k, embedding_text=k) for k in ('a', 'a', 'b', 'unused')])
        pairs = [dict(left='a', right='b')]
        rr = SimpleNamespace(config={'instruction':'find'}, prefix=[1], suffix=[2],
                             tokenizer=lambda texts, **kw: {'input_ids': [[4] * len(t) for t in texts]})
        label = train.encode_report(rr, inp, pairs, ['a'], 1536)
        kd = train.encode_report(rr, inp, pairs, ['a'], 1536, {'a': 1., 'b': 4.})
        self.assertEqual(label['ids'], kd['ids'])
        self.assertEqual(label['file_chunks'], [[0, 1], [2]])
        self.assertEqual(label['pairs'], [(0, 1)])
        self.assertEqual(kd['pairs'], [(0, 1, -3.)])
        with self.assertRaises(ValueError):
            train.encode_report(rr, inp, pairs, ['a'], 10)
        with self.assertRaises(ValueError):
            train.encode_report(rr, inp, pairs, ['b'], 1536)
        with self.assertRaises(ValueError):
            train.encode_report(rr, inp, pairs, ['a'], 1536, {'a': 0.})

    def test_both_gradients_and_chunk_ties(self):
        for role, pairs in [('label', [(0, 1), (0, 2)]), ('kd', [(0, 1, -3.), (0, 2, 0.)])]:
            logits = torch.nn.Parameter(torch.tensor([1., 1., 0., .5, -2.]))
            group = dict(file_chunks=[[0, 1], [2, 3], [4]], ids=[[i] for i in range(5)], pairs=pairs, role=role)
            scores = logits[[0, 3, 4]]
            expected = (torch.nn.functional.softplus(scores[1:] - scores[0]).mean() if role == 'label'
                        else ((scores[0] - scores[1:] - torch.tensor([-3., 0.])) ** 2).mean())
            grad, = torch.autograd.grad(expected / 4, logits)
            with patch.object(train, 'score_logits', lambda rr, ids: logits[[r[0] for r in ids]]):
                actual = train.update_report(None, group, 2, 4)
            self.assertAlmostEqual(actual, float(expected.detach()))
            torch.testing.assert_close(logits.grad, grad)

    def test_label_training_never_loads_teacher_targets(self):
        pair = dict(left='a', right='b')
        def mock_read(path):
            return {'pairs.json': {'row': [pair] * 12},
                    'train.json': [dict(id='row', gold=['a'], input_file='x', input_sha256='y')]}[path.name]
        with patch.object(run, 'read', mock_read), patch.object(run, 'checked', return_value={}), \
             patch.dict(run.CFG, train_reports=1), patch.object(run, 'encode_report',
                return_value={'pairs': [pair] * 12, 'role': 'label'}) as encode:
            run.training_set(None, 'label')
            self.assertIsNone(encode.call_args.args[-1])

    def test_unlocked_test_split_refused(self):
        with patch.object(run, 'verify_lock', side_effect=ValueError('unlocked')):
            with self.assertRaisesRegex(ValueError, 'unlocked'):
                next(split_rows('test'))


class Inference(unittest.TestCase):
    def setUp(self):
        paths = [f'{n}.py' for n in range(13)]
        self.inp = dict(status='ok', paths=paths, query='Q', prior=dict.fromkeys(paths, 0.),
                        documents=[dict(file_path=p, chunk_id=f'chunk{i}', embedding_text=p)
                                   for i, p in enumerate(paths)])

    def test_shared_scores_and_e2(self):
        calls = []
        def score(model, q, docs, role, joint=False):
            calls.append((model, role, joint))
            values = [0.] * len(docs)
            if joint and role == 'kd':
                self.assertIn('[Code fragment 1]', docs[0])
                values[-1] = 1.
            return values, {'rows': len(docs)}
        with patch.object(evaluation, 'score', score):
            e3 = evaluation.forward('kd_model', self.inp, 'E3')
            e3['identity'] = dict(input='same', max='same')
            e2 = evaluation.forward('base_model', self.inp, 'E2', e3)
            e2['identity'] = dict(input='same', max='same')
            self.assertEqual(calls, [('kd_model', 'kd', False), ('kd_model', 'kd', True),
                                     ('base_model', 'base', True)])
            self.assertEqual(e3['ranking'][0], '9.py')
            self.assertEqual(e2['ranking'][0], '0.py')
            self.assertEqual(e3['ranking'][10:], e2['ranking'][10:])
            evaluation.replay(self.inp, e2, e2['identity'], e3)
            with self.assertRaises(ValueError):
                evaluation.forward(None, self.inp, 'E2')
            corrupt = copy.deepcopy(e3)
            corrupt['chunks'][0] += 1
            with self.assertRaises(ValueError):
                evaluation.replay(self.inp, e2, e2['identity'], corrupt)

    def test_scores_reject_corruption(self):
        with self.assertRaises(ValueError):
            fuse(['a'], {'a': 1.}, {}, {'a': 0.})
        with self.assertRaises(ValueError):
            file_max(['a'], [dict(file_path='a')], [float('nan')])
        with self.assertRaises(ValueError):
            file_max(['a', 'b'], [dict(file_path='a')], [0.])
        self.assertEqual(fuse(['a', 'b'], {'a': 1., 'b': 0.}, {'a': 0., 'b': 0.}, {'a': 0., 'b': 1.}),
                         ['b', 'a'])

    def test_failures_are_empty(self):
        inp = dict(status='failed', paths=[], documents=[], prior={})
        result = evaluation.forward(None, inp, 'E4')
        self.assertEqual(evaluation.replay(inp, dict(**result, identity={}), {}), [])
        self.assertEqual(exact_ap(result['ranking'], ['gold']), 0)


if __name__ == '__main__':
    unittest.main()
