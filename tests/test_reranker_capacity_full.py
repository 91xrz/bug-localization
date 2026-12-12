"""Integrity and resume checks for extending the audited500 to full SWE."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
spec = importlib.util.spec_from_file_location('capacity_full', ROOT / 'scripts/experiments/run_reranker_capacity_full.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def identity(position=1, row=0):
    return dict(position=position, dataset_row=row, repository='org/project', issue_id=row+100,
                before_fix_sha='before', query_sha256='query', labels_sha256='labels')


def fixtures(position=1, row=0, count=12):
    order = [f'f{i}.py' for i in range(count)]
    docs = [dict(chunk_id=f'c{i}', file_path=p, embedding_text=f'code {i}', start_line=1, end_line=2)
            for i, p in enumerate(order)]
    inp = {**identity(position, row), 'status': 'ok', 'query': 'reported behavior',
           'new_order': order, 'documents': docs, 'packets': runner.file_packets(docs)}
    feat = {**identity(position, row), 'status': 'ok', 'gold': ['f0.py'],
            'prior': {p: .2 for p in order}}
    return inp, feat


class FullCapacityChecks(unittest.TestCase):
    def test_cache_identity_uses_dataset_identity_not_position(self):
        inp, feat = fixtures(position=7, row=6)
        cached, cached_feat = deepcopy(inp), deepcopy(feat)
        cached['position'] = cached_feat['position'] = 1
        runner.agree_cache_inputs(inp, feat, cached, cached_feat)
        cached['dataset_row'] = 7
        with self.assertRaisesRegex(ValueError, 'identity'):
            runner.agree_cache_inputs(inp, feat, cached, cached_feat)

    def test_cache_rejects_changed_query_candidate_document_order_or_packet(self):
        inp, feat = fixtures()
        for name in ('query', 'new_order', 'documents', 'packets'):
            cached = deepcopy(inp)
            if name == 'query':
                cached[name] += ' added context'
            elif name == 'packets':
                cached[name][0]['document'] += ' additional evidence'
            else:
                cached[name] = list(reversed(cached[name]))
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                runner.agree_cache_inputs(inp, feat, cached, feat)

    def test_cache_rejects_changed_labels_prior_or_status(self):
        inp, feat = fixtures()
        for name, value in [('gold', ['different.py']), ('prior', {**feat['prior'], 'f0.py': .3}),
                            ('status', 'failed')]:
            cached_feat = {**feat, name: value}
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                runner.agree_cache_inputs(inp, feat, inp, cached_feat)

    def test_small_candidate_pools_keep_own_max_head_and_tail(self):
        for count in (5, 33, 35):
            inp, feat = fixtures(count=count)
            chunks = [{**d, 'score': float(i)} for i, d in enumerate(inp['documents'])]
            base = list(reversed(inp['new_order']))
            joint = [{'file_path': p, 'score': 0.} for p in base[:10]]
            feat['prior'][base[-1]] = 100000.
            result = runner.rank_scores(inp['new_order'], chunks, joint, feat['prior'])
            self.assertEqual(result['Max'], base)
            self.assertEqual(set(result['ABC'][:10]), set(base[:10]))
            self.assertEqual(result['ABC'][10:], base[10:])
            self.assertEqual(len(result['ABC']), count)

    def test_failed_cache_can_remap_308_to_full1274_and_preserve_zero(self):
        inp, feat = fixtures(position=1274, row=1273)
        inp.update(status='failed', query='', new_order=[], documents=[], packets=[])
        feat.update(status='failed', prior={}, gold=['miss.py'])
        cached, cached_feat = deepcopy(inp), deepcopy(feat)
        cached['position'] = cached_feat['position'] = 308
        runner.agree_cache_inputs(inp, feat, cached, cached_feat)
        scores = runner.metrics([], feat['gold'])
        for key in ('average_precision_at_k', 'reciprocal_rank_at_k', 'top_1', 'top_10', 'hit50'):
            self.assertEqual(scores[key], 0)

    def test_immutable_prepare_resume_refuses_to_replace_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'input.json'
            runner.immutable_save(path, {'query': 'original'})
            checksum = runner.sha256_file(path)
            runner.immutable_save(path, {'query': 'original'})
            with self.assertRaisesRegex(ValueError, 'artifact differs'):
                runner.immutable_save(path, {'query': 'changed'})
            self.assertEqual(runner.sha256_file(path), checksum)

    def make_worker_fixture(self, out):
        model = {'files_sha256': {'weight': 'frozen'}, 'path': 'model'}
        protocol = {'config': {'arms': {'4B': {'physical_gpu': 1, 'model_path': 'model',
                     'chunk_batch_size': 8, 'joint_batch_size': 4}}, 'head': 10,
                     'chunk_max_tokens': 1536, 'joint_max_tokens': 4096,
                     'packet_weight': .25, 'prior_weight': 4.},
                    'reranker': {}, 'model_files_sha256': {'4B': model['files_sha256']}}
        runner.save(out / 'protocol.json', protocol)
        folder = out / 'arms/4B'
        runner.save(folder / 'model.json', model)
        psha, msha = runner.sha256_file(out/'protocol.json'), runner.sha256_file(folder/'model.json')
        plans = []
        for pos in range(1, 5):
            inp, feat = fixtures(position=pos, row=pos-1)
            partition = 'development500' if pos <= 2 else 'remaining1794'
            inp['partition'] = feat['partition'] = partition
            ip, fp = out/'inputs'/f'{pos:04d}.json', out/'features'/f'{pos:04d}.json'
            runner.save(ip, inp); runner.save(fp, feat)
            entry = {**identity(pos, pos-1), 'status': 'ok', 'partition': partition,
                     'cache_position': pos if pos <= 2 else None,
                     'input_file': str(ip.relative_to(out)), 'input_sha256': runner.sha256_file(ip),
                     'feature_file': str(fp.relative_to(out)), 'feature_sha256': runner.sha256_file(fp)}
            plans.append(entry)
            if pos <= 3:
                case = {**{k: entry[k] for k in runner.IDENTITY}, 'status': 'ok', 'partition': partition,
                        'arm': '4B', 'input_sha256': entry['input_sha256'], 'feature_sha256': entry['feature_sha256'],
                        'protocol_sha256': psha, 'model_identity_sha256': msha, 'reused_from500': pos <= 2}
                target = folder / 'cases' / f'{pos:04d}.json'
                runner.save(target, case)
                runner.save(folder / 'records' / target.name,
                            {'path': str(target.relative_to(folder)), 'sha256': runner.sha256_file(target)})
        runner.save(out/'plan.json', plans)
        cuda = SimpleNamespace(synchronize=lambda *a: None, reset_peak_memory_stats=lambda *a: None,
                               max_memory_allocated=lambda *a: 100., max_memory_reserved=lambda *a: 120.)
        torch = SimpleNamespace(set_num_threads=lambda *a: None, cuda=cuda)
        calls = []
        class Scorer:
            def __init__(self, root, config):
                self.identity = model
                self.config = config
                self.model = SimpleNamespace(device='cuda:0')
            def score(self, query, docs):
                calls.append(len(docs))
                return [{'score': 0., 'probability': .5, 'input_tokens': 30} for d in docs]
        return protocol, torch, Scorer, calls

    def test_worker_limit_counts_new_inference_not_imported_or_resumed_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            protocol, torch, scorer, calls = self.make_worker_fixture(out)
            before = {p.name: runner.sha256_file(p) for p in (out/'arms/4B/cases').glob('*.json')}
            with patch.object(runner, 'verify', return_value=protocol), patch.object(runner, 'ShardedLocalReranker', scorer), \
                 patch.dict(sys.modules, {'torch': torch}), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1'}):
                runner.worker(out, '4B', limit=1)
            progress = runner.read(out/'arms/4B/progress.json')
            self.assertEqual((progress['stage'], progress['processed'], progress['cached500'],
                              progress['fresh'], progress['new_this_session']), ('partial', 4, 2, 2, 1))
            self.assertEqual(calls, [12, 10])
            self.assertFalse(runner.read(out/'arms/4B/cases/0004.json')['reused_from500'])
            for name, checksum in before.items():
                self.assertEqual(runner.sha256_file(out/'arms/4B/cases'/name), checksum)

    def test_worker_rejects_lost_imported_cache_instead_of_silently_rescoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            protocol, torch, scorer, calls = self.make_worker_fixture(out)
            (out/'arms/4B/records/0001.json').unlink()
            with patch.object(runner, 'verify', return_value=protocol), patch.object(runner, 'ShardedLocalReranker', scorer), \
                 patch.dict(sys.modules, {'torch': torch}), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1'}):
                with self.assertRaisesRegex(ValueError, 'Missing imported500'):
                    runner.worker(out, '4B', limit=1)
            self.assertEqual(calls, [])


if __name__ == '__main__':
    unittest.main()
