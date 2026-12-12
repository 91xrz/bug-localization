import copy
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('b_distilled_test', ROOT / 'scripts/experiments/run_b_generator_distilled.py')
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)
runtime = runner.load_runtime(ROOT / 'results/frozen_baselines/full_distilled_0p6b_20261204_v1')


def prepared():
    paths = ['z.py', 'a.py', 'b.py']
    ranks = [{'file_path': path, 'rank': i + 1} for i, path in enumerate(paths)]
    return {'position': 1, 'dataset_row': 0, 'repository': 'example/project', 'issue_id': 1,
            'before_fix_sha': 'a' * 40, 'query_sha256': 'querysha', 'labels_sha256': 'labelsha',
            'status': 'ok', 'query': 'original report', 'gold': ['z.py'],
            'ab_order': list(reversed(paths)), 'a_ranking': ranks, 'b_ranking': ranks,
            'chunk_ids': {p: [p + ':1'] for p in paths},
            'documents': [{'file_path': p, 'chunk_id': p + ':1', 'embedding_text': 'code ' + p,
                           'start_line': 1, 'end_line': 2} for p in reversed(paths)],
            'prior': {p: .5 for p in paths}}


class FakeScorer:
    def __init__(self):
        self.identity = {'base': 'frozen'}
        self.calls = 0

    def score(self, query, documents):
        self.calls += 1
        return [{'score': float(i), 'input_tokens': 20} for i, _ in enumerate(documents)]


class FakePipeline:
    def __init__(self, bundle, variant, seed, device, manifest):
        self.variant, self.seed = variant, seed
        self.scorers = {'max': FakeScorer(), 'joint': FakeScorer()}
        self.adapter_hashes = {'max': None if variant == 'original_0p6b' else 'max_seed' + str(seed),
                               'joint': 'joint_seed' + str(seed) if variant == 'full_distilled' else None}

    def score(self, inp, prior):
        scores = self.scorers['max'].score(inp['query'], [d['embedding_text'] for d in inp['documents']])
        chunks = [{**value, 'chunk_id': doc['chunk_id'], 'file_path': doc['file_path']}
                  for doc, value in zip(inp['documents'], scores)]
        order, maximum = runtime.aggregate_max(inp['new_order'], chunks)
        return {'status': 'ok', 'variant': self.variant, 'seed': self.seed,
                'chunk_scores': chunks, 'max_scores': maximum, 'orders': {'Max': order, 'C': order},
                'input_content_sha256': runtime.json_digest(inp), 'prior_content_sha256': runtime.json_digest(prior)}


class DistilledSwapTests(unittest.TestCase):
    def test_bundle_proof_detects_file_changes_and_restores_verifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            (bundle / 'manifest.json').write_text('{}')
            (bundle / 'model').write_text('model')
            manifest = runner.sha256_file(bundle / 'manifest.json')
            proof = runner.VerifiedBundleProof(bundle, manifest, {'status': 'passed', 'manifest_sha256': manifest})
            original = lambda *_: 'original'
            fake_runtime = SimpleNamespace(verify_bundle=original)
            with self.assertRaisesRegex(RuntimeError, 'interrupt'):
                with proof.reuse_for_construction(fake_runtime):
                    self.assertEqual(fake_runtime.verify_bundle(bundle, manifest)['status'], 'passed')
                    raise RuntimeError('interrupt')
            self.assertIs(fake_runtime.verify_bundle, original)
            (bundle / 'model').write_text('changed')
            with self.assertRaisesRegex(ValueError, 'changed after'):
                proof.verify(bundle, manifest)

    def test_conversion_preserves_pool_and_evidence_but_restores_frozen_batch_order(self):
        source = prepared()
        inp, prior = runner.convert_prepared(source, runtime)
        self.assertEqual(inp['new_order'], source['ab_order'])
        self.assertEqual([d['file_path'] for d in inp['documents']], ['z.py', 'a.py', 'b.py'])
        self.assertEqual({d['chunk_id'] for d in inp['documents']}, {d['chunk_id'] for d in source['documents']})
        self.assertEqual(inp['packets'], runtime.canonical_packets(source['documents']))
        self.assertEqual(prior, source['prior'])
        self.assertNotIn('gold', inp)
        self.assertNotIn('b_ranking', inp)

    def test_failed_generation_has_no_pool_or_evidence(self):
        source = {**prepared(), 'status': 'failed', 'ab_order': [], 'documents': [], 'prior': {}}
        inp, prior = runner.convert_prepared(source, runtime)
        self.assertEqual((inp['new_order'], inp['documents'], inp['packets'], prior), ([], [], [], {}))
        with self.assertRaises(ValueError):
            runner.convert_prepared({**source, 'prior': {'a.py': .5}}, runtime)

    def test_same_seed_variants_compute_student_max_only_once_per_case(self):
        inp, prior = runner.convert_prepared(prepared(), runtime)
        pair = runner.PairedPipelines(runtime, Path('/unused'), 20261203, 'manifest', FakePipeline)
        self.assertIs(pair.full.scorers['max'], pair.control.scorers['max'])
        self.assertIs(pair.original.scorers['joint'], pair.control.scorers['joint'])
        self.assertIsNot(pair.full.scorers['joint'], pair.control.scorers['joint'])
        values = pair.score(inp, prior)
        self.assertEqual(set(values), set(runner.VARIANTS))
        self.assertEqual(pair.shared.scorer.calls, 1)
        self.assertEqual(pair.shared.reused_calls, 1)
        self.assertEqual(values['max_only']['chunk_scores'], values['full_distilled']['chunk_scores'])
        self.assertIsNone(values['original_0p6b']['seed'])
        pair.score(inp, prior)
        self.assertEqual(pair.shared.scorer.calls, 2)

    def test_max_cache_rejects_different_query_or_document_order(self):
        shared = runner.SharedMaxScorer(FakeScorer(), runtime)
        shared.score('original', ['a', 'b'])
        for query, docs in [('changed', ['a', 'b']), ('original', ['b', 'a'])]:
            with self.assertRaisesRegex(ValueError, 'different Max inputs'):
                shared.score(query, docs)

    def test_original_control_reuse_requires_same_evidence_and_first_seed_checksum(self):
        source = prepared()
        meta = {key: source[key] for key in runner.FIELDS}
        inp, prior = runner.convert_prepared(source, runtime)
        original = FakePipeline(None, 'original_0p6b', None, None, None).score(inp, prior)
        original.update(bundle_manifest_sha256='manifest', model_files_sha256={'model': 'hash'},
                        adapter_sha256={'max': None, 'joint': None})
        protocol = {'seed': 20261204, 'config': {'manifest_sha256': 'manifest'}}
        with tempfile.TemporaryDirectory() as tmp:
            arm = Path(tmp)
            path = arm / 'distilled/seed20261203/0001.json'
            runner.save(path.parent / 'protocol.json', {**protocol, 'seed': 20261203})
            record = {'sample': meta, 'prepared_sha256': 'prepared', 'generation_sha256': 'generation',
                      'input': inp, 'prior': prior, 'variants': {'original_0p6b': original}, 'seed': 20261203,
                      'protocol_sha256': runner.sha256_file(path.parent / 'protocol.json')}
            runner.save_sealed(path, record)
            args = ('prepared', 'generation', runtime, protocol, {'model': 'hash'})
            actual, lineage = runner.original_from_first_seed(arm, meta, inp, prior, *args)
            self.assertEqual(actual, original)
            self.assertEqual(lineage['sha256'], runner.sha256_file(path))
            with self.assertRaisesRegex(ValueError, 'differs'):
                runner.original_from_first_seed(arm, meta, {**inp, 'query': 'changed'}, prior, *args)
            with self.assertRaisesRegex(ValueError, 'different frozen protocol/model'):
                runner.original_from_first_seed(arm, meta, inp, prior, 'prepared', 'generation', runtime,
                                                protocol, {'model': 'different'})
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                runner.original_from_first_seed(arm, meta, inp, prior, *args)

    def test_second_seed_does_not_construct_an_original_pipeline(self):
        pair = runner.PairedPipelines(runtime, Path('/unused'), 20261204, 'manifest', FakePipeline)
        self.assertIsNone(pair.original)
        inp, prior = runner.convert_prepared(prepared(), runtime)
        self.assertEqual(set(pair.score(inp, prior)), {'max_only', 'full_distilled'})


if __name__ == '__main__':
    unittest.main()
