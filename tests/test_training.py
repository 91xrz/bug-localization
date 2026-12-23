from fractions import Fraction
import hashlib
from itertools import product
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import torch
from torch.nn import functional as F
from hyrer.config import ROOT, load_config, read_json
from hyrer.training import objective as mixed
from hyrer.training import examples as train
from hyrer.training import train as training
from hyrer.training.examples import objective
from hyrer.reranking.fusion import select_pairs, best_trial, exact_ap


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
        self.assertEqual(select_pairs('id', ['a', 'b'], ['a', 'b']), [])
        pairs = select_pairs('id', list('abcdefgh'), list('abcdef'))
        self.assertEqual(len({(p['left'], p['right']) for p in pairs}), 12)
        self.assertEqual(set(p['right'] for p in pairs), {'g', 'h'})
        short = select_pairs('id', ['a', 'b'], ['a'])
        self.assertEqual(short, [dict(left='a', right='b', kind='high')])
        with self.assertRaises(ValueError):
            select_pairs('id', ['a', 'a'], ['a'])

    def test_every_small_cartesian_product_is_kept_once(self):
        for n_pos in range(1, 13):
            for n_neg in range(1, 12 // n_pos + 1):
                with self.subTest(positives=n_pos, negatives=n_neg):
                    pos = [f'p{i}' for i in range(n_pos)]
                    neg = [f'n{i}' for i in range(n_neg)]
                    pairs = select_pairs('id', neg + pos, pos + ['missing'])
                    self.assertCountEqual([(p['left'], p['right']) for p in pairs], product(pos, neg))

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
        decoupled = dict(inp, documents=[
            dict(file_path=k, index_text='idx_' + k, rerank_text=k)
            for k in ('a', 'a', 'b', 'unused')])
        decoupled_group = train.encode_report(rr, decoupled, pairs, ['a'], 1536)
        self.assertEqual(decoupled_group['ids'], label['ids'])
        with self.assertRaises(ValueError):
            train.encode_report(rr, inp, pairs, ['a'], 10)
        with self.assertRaises(ValueError):
            train.encode_report(rr, inp, pairs, ['b'], 1536)
        with self.assertRaises(ValueError):
            train.encode_report(rr, inp, pairs, ['a'], 1536, {'a': 0.})

    def test_legacy_training_config_is_separate_from_single_a(self):
        legacy = dict(input={}, dataset_row=0)
        single = dict(input={'mode': 'single_route'}, dataset_row=1)
        self.assertEqual(training.default_training_config([legacy]), ROOT / 'configs/training.yaml')
        with patch.object(training.SWEProtocol, '_rows', return_value=[legacy, single]):
            with self.assertRaisesRegex(ValueError, 'Cannot mix'):
                training.validate_records([legacy, single])

    def test_single_a_train_uses_actual_pairs_and_equal_report_weights(self):
        from copy import deepcopy
        rows = []
        for issue, paths in enumerate((['a', 'b'], ['a', 'b', 'c'], ['a'], ['b'])):
            docs = [dict(file_path=p, chunk_id=p, index_text='idx_' + p, rerank_text=p) for p in paths]
            inp = dict(mode='single_route', candidate_policy='single_A', retrieval_backend='local_exact_cosine',
                       status='ok', query='bug', A=paths, paths=paths, prior=dict.fromkeys(paths, 0.), documents=docs)
            rows.append(dict(repository='tiny', issue_id=issue, before_fix_sha='sha', input=inp, gold=['a'],
                             position=issue + 1, dataset_row=issue, query_sha256='query'))
        split = [dict(row, labels_sha256=hashlib.sha256(b'["a"]').hexdigest()) for row in rows]
        self.assertEqual(training.default_training_config(rows), ROOT / 'configs/training-single-a.yaml')
        config = load_config(training.default_training_config(rows))
        config.update(epochs=1, gradient_checkpointing=False)
        base = SimpleNamespace(score=lambda q, docs: [{'score': 0.} for _ in docs])
        teacher_scores = {'a': 3., 'b': 2., 'c': 0.}
        teacher = SimpleNamespace(score=lambda q, docs: [{'score': teacher_scores[d]} for d in docs])

        # A zero-initialized projection gives every file score zero until the first optimizer step.
        model = torch.nn.Module()
        model.config = SimpleNamespace()
        model.q_proj = torch.nn.Linear(1, 1, bias=False)
        torch.nn.init.zeros_(model.q_proj.weight)
        rr = SimpleNamespace(model=model, identity={'files_sha256': {}}, config={'instruction': 'find'},
                             prefix=[], suffix=[],
                             tokenizer=lambda texts, **kw: {'input_ids': [[ord(t[-1])] for t in texts]})

        def score(reranker, ids):
            return reranker.model.q_proj(torch.tensor(ids, dtype=torch.float32)).flatten()

        with (TemporaryDirectory() as tmp, patch.object(training.SWEProtocol, '_rows', return_value=split),
              patch('hyrer.reranking.model.LocalReranker', side_effect=[base, teacher, rr, deepcopy(rr)]),
              patch.object(mixed, 'score_logits', score)):
            output = Path(tmp) / 'run'
            model_config = dict(model_path='tiny', max_tokens=1536)
            supervised = training.prepare_supervision(rows, model_config, config)
            self.assertEqual([len(row['teacher_scores']) for row in supervised], [2, 3, 0, 0])
            training.train(supervised, model_config, config, output)
            protocol = read_json(output / 'protocol.json')
            epoch = read_json(output / 'epoch1/training.json')
            control = Path(tmp)/'unscaled'
            training.train(supervised, model_config, dict(config,unscaled_kd=True), control)
            unscaled = read_json(control/'protocol.json')
            unscaled_epoch = read_json(control/'epoch1/training.json')
        self.assertEqual(protocol['retrieval_backend'], 'local_exact_cosine')
        self.assertEqual((protocol['eligible_reports'], protocol['pair_count']), (2, 3))
        self.assertEqual((epoch['reports'], epoch['pairs']), (2, 3))
        # RMS across all margins [1] and [1, 3], then a mean within each report and across reports.
        scale = math.sqrt((1 + 1 + 9) / 3)
        self.assertAlmostEqual(protocol['scale'], scale)
        self.assertAlmostEqual(epoch['scale'], scale)
        mean_kd = (1 + (1 + 9) / 2) / (2 * scale**2)
        self.assertAlmostEqual(epoch['mean_loss'], math.log(2) + config['eta'] * mean_kd, places=6)
        self.assertEqual(unscaled,dict(protocol,unscaled_kd=True,scale=1.,calibration_rms=scale))
        self.assertEqual(unscaled_epoch['scale'],1.)
        self.assertAlmostEqual(unscaled_epoch['mean_loss'], math.log(2)+config['eta']*3.,places=6)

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
