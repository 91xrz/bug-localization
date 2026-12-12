"""Frozen baseline integrity and ranking behavior, without loading a model."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('frozen_entrypoint', ROOT / 'scripts/experiments/run_frozen_distilled_baseline.py')
runtime = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runtime)


class FrozenInferenceTests(unittest.TestCase):
    def make_input(self, count=12):
        paths = [f'f{i}.py' for i in range(count)]
        docs = [{'chunk_id': f'{i}:b', 'file_path': path, 'embedding_text': f'code {i}'}
                for i, path in enumerate(paths)]
        inp = {'status': 'ok', 'query': 'original report', 'new_order': paths,
               'documents': docs, 'packets': runtime.canonical_packets(docs)}
        return inp, dict.fromkeys(paths, 0.)

    def test_stable_max_and_fusion_ties_keep_input_and_max_order(self):
        inp, prior = self.make_input()
        chunks = [{**doc, 'score': 1.} for doc in inp['documents']]
        maximum_order, maximum = runtime.aggregate_max(inp['new_order'], chunks)
        self.assertEqual(maximum_order, inp['new_order'])
        joint = dict.fromkeys(maximum_order[:10], 0.)
        self.assertEqual(runtime.fuse(maximum_order, maximum, joint, prior), maximum_order)
        joint['f8.py'] = 1.
        order = runtime.fuse(maximum_order, maximum, joint, prior)
        self.assertEqual(order[0], 'f8.py')
        self.assertEqual(order[1:10], [p for p in maximum_order[:10] if p != 'f8.py'])
        self.assertEqual(order[10:], maximum_order[10:])

    def test_prior_and_raw_joint_scale_affect_fused_ranking(self):
        order = ['a', 'b', 'c']
        maximum = {'a': 3., 'b': 2., 'c': 1.}
        joint = {'a': 0., 'b': 4., 'c': 0.}
        prior = {'a': 0., 'b': 0., 'c': 1.}
        self.assertEqual(runtime.fuse(order, maximum, joint, prior), ['c', 'b', 'a'])

    def test_joint_cannot_replace_head_membership(self):
        inp, prior = self.make_input()
        paths = inp['new_order']
        maximum = dict.fromkeys(paths, 0.)
        bad_joint = dict.fromkeys(paths[1:11], 0.)
        with self.assertRaisesRegex(ValueError, 'exactly'):
            runtime.fuse(paths, maximum, bad_joint, prior)

    def test_prior_inventory_and_finite_numeric_values_required(self):
        inp, prior = self.make_input()
        for bad in ({}, {**prior, 'unknown': 1.}, {**prior, 'f0.py': float('nan')},
                    {**prior, 'f0.py': float('inf')}, {**prior, 'f0.py': True}):
            with self.subTest(prior=bad), self.assertRaisesRegex(ValueError, 'Prior'):
                runtime.validate_input(inp, bad)

    def test_prior_respects_the_frozen_structural_score_range(self):
        inp, prior = self.make_input(2)
        prior.update({'f0.py': 0., 'f1.py': 1.5})
        self.assertEqual(len(runtime.validate_input(inp, prior)), 2)
        for score in (-1e-15, 1.500000000000001):
            with self.subTest(score=score), self.assertRaisesRegex(ValueError, r'\[0, 1.5\]'):
                runtime.validate_input(inp, {**prior, 'f0.py': score})

    def test_packet_order_is_canonical_and_tampered_packet_rejected(self):
        inp, prior = self.make_input(1)
        inp['documents'].append({'chunk_id': '0:a', 'file_path': 'f0.py', 'embedding_text': 'earlier identity'})
        inp['packets'] = runtime.canonical_packets(inp['documents'])
        self.assertEqual(runtime.validate_input(inp, prior)[0]['chunk_ids'], ['0:a', '0:b'])
        inp['packets'][0]['document'] += '\nchanged evidence'
        with self.assertRaisesRegex(ValueError, 'canonical'):
            runtime.validate_input(inp, prior)

    def test_duplicate_or_too_many_chunks_rejected(self):
        inp, prior = self.make_input(1)
        inp['documents'].append(copy.deepcopy(inp['documents'][0]))
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            runtime.validate_input(inp, prior)
        inp['documents'] = [{'chunk_id': str(i), 'file_path': 'f0.py', 'embedding_text': 'code'} for i in range(4)]
        inp['packets'] = runtime.canonical_packets(inp['documents'])
        with self.assertRaisesRegex(ValueError, 'three'):
            runtime.validate_input(inp, prior)

    def test_failed_input_remains_empty(self):
        inp = {'status': 'upstream_failure', 'new_order': [], 'documents': [], 'packets': []}
        self.assertEqual(runtime.validate_input(inp, {}), [])
        inp['documents'] = [{'unexpected': 'evidence'}]
        with self.assertRaisesRegex(ValueError, 'Failed input'):
            runtime.validate_input(inp, {})


class FrozenBundleIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / 'inference.json').write_text('{}\n')
        self.manifest = {'schema_version': 1, 'files': {'inference.json': {
            'sha256': runtime.sha256_file(self.root / 'inference.json'), 'size': 3}}}
        self.write_manifest()

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self):
        (self.root / 'manifest.json').write_text(json.dumps(self.manifest))

    def test_valid_bundle_and_registered_manifest(self):
        checksum = runtime.sha256_file(self.root / 'manifest.json')
        self.assertEqual(runtime.verify_bundle(self.root, checksum)['files'], 1)
        with self.assertRaisesRegex(ValueError, 'registered'):
            runtime.verify_bundle(self.root, '0' * 64)

    def test_same_size_tampering_is_detected(self):
        (self.root / 'inference.json').write_text('[]\n')
        with self.assertRaisesRegex(ValueError, 'changed'):
            runtime.verify_bundle(self.root)

    def test_extra_file_is_not_silently_accepted(self):
        (self.root / 'extra').write_text('untracked')
        with self.assertRaisesRegex(ValueError, 'Unlisted'):
            runtime.verify_bundle(self.root)

    def test_escape_and_noncanonical_paths_rejected(self):
        for path in ('../outside', '/absolute', 'a/../b', './inference.json', 'a//b', 'a\\b'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                runtime.bundle_path(self.root, path)

    def test_symlink_file_and_directory_rejected(self):
        (self.root / 'link').symlink_to(self.root / 'inference.json')
        with self.assertRaisesRegex(ValueError, 'symlink'):
            runtime.verify_bundle(self.root)
        (self.root / 'link').unlink()
        (self.root / 'nested').symlink_to(self.root, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            runtime.bundle_path(self.root, 'nested/inference.json')


class FakeScorer:
    def __init__(self):
        self.identity = {'files_sha256': {'model.safetensors': 'base-weight-identity'}}
        self.config = {'instruction': 'frozen instruction'}
        self.prefix, self.suffix = [1], [2]
        self.calls = []

    def tokenizer(self, texts, **kwargs):
        return {'input_ids': [[3, 4, 5] for _ in texts]}

    def score(self, query, documents):
        self.calls.append((query, list(documents)))
        return [{'score': 0., 'probability': .5, 'input_tokens': 5} for _ in documents]


class OriginalJointCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.inp, self.prior = FrozenInferenceTests.make_input(self, 2)
        self.relative_case = 'original_joint_cache/cases/0001.json'
        (self.root / 'original_joint_cache/cases').mkdir(parents=True)
        self.base_files = FakeScorer().identity['files_sha256']
        self.index = {'schema_version': 1, 'base_files_sha256': self.base_files,
                      'instruction': 'frozen instruction', 'joint_max_tokens': 4096,
                      'entries': {runtime.json_digest(self.inp): self.relative_case}}
        packet = self.inp['packets'][0]
        self.case = {'input_content_sha256': runtime.json_digest(self.inp),
                     'input_file_sha256': '1' * 64,
                     'source_predictions': ['predictions/original_0p6b/train/cases/0001.json'],
                     'scores': {packet['file_path']: {
                         'file_path': packet['file_path'], 'score': 9.,
                         'packet_sha256': runtime.packet_digest(self.inp['query'], packet),
                         'source': 'historical2294', 'source_score_sha256': '2' * 64}}}
        self.write_cache()

    def tearDown(self):
        self.temp.cleanup()

    def write_cache(self):
        (self.root / 'original_joint_cache/index.json').write_text(json.dumps(self.index))
        (self.root / self.relative_case).write_text(json.dumps(self.case))

    def cache(self):
        return runtime.FrozenOriginalJointCache(self.root, 'original_joint_cache/index.json',
                                                self.base_files, 'frozen instruction', 4096)

    def pipeline(self, distilled=False, fresh_joint=False):
        pipe = runtime.FrozenDistilledPipeline.__new__(runtime.FrozenDistilledPipeline)
        pipe.bundle = self.root
        pipe.variant = 'full_distilled' if distilled else 'max_only'
        pipe.seed = 20261203
        pipe.verification = {'manifest_sha256': '0' * 64}
        pipe.fresh_joint = fresh_joint
        pipe.adapter_hashes = {'max': 'max-adapter', 'joint': 'joint-adapter' if distilled else None}
        pipe.scorers = {'max': FakeScorer(), 'joint': FakeScorer()}
        pipe.packet_builder = runtime.canonical_packets
        pipe.original_joint_cache = self.cache()
        return pipe

    def test_reuses_exact_cached_packet_and_infers_only_missing_file(self):
        pipe = self.pipeline()
        result = pipe.score(self.inp, self.prior)
        self.assertEqual(result['joint_counts'], {'reused': 1, 'fresh': 1})
        cached, fresh = result['joint_scores']
        self.assertEqual(cached['score'], 9.)
        self.assertEqual(cached['scoring_mode'], 'cached_original_joint')
        self.assertEqual(cached['source'], 'historical2294')
        self.assertEqual(cached['reused_from'], self.relative_case)
        self.assertEqual(cached['input_tokens'], 5)
        self.assertEqual(cached['input_tokens_source'], 'reencoded_frozen_prompt')
        self.assertEqual(fresh['scoring_mode'], 'fresh_joint')
        self.assertEqual(len(pipe.scorers['max'].calls[0][1]), 2)
        self.assertEqual(pipe.scorers['joint'].calls[0][1], [self.inp['packets'][1]['document']])

    def test_input_change_is_cache_miss_including_report_identity(self):
        for key, value in (('query', 'a different report'), ('position', 99)):
            with self.subTest(key=key):
                pipe = self.pipeline()
                result = pipe.score({**self.inp, key: value}, self.prior)
                self.assertEqual(result['joint_counts'], {'reused': 0, 'fresh': 2})

    def test_mismatched_model_prompt_and_budget_rejected(self):
        for key, value in (('base_files_sha256', {'model.safetensors': 'different'}),
                           ('instruction', 'different instruction'), ('joint_max_tokens', 8192)):
            with self.subTest(key=key):
                old = self.index[key]
                self.index[key] = value
                self.write_cache()
                with self.assertRaisesRegex(ValueError, 'identity or prompt'):
                    self.cache()
                self.index[key] = old

    def test_wrong_cached_packet_is_an_error_not_a_silent_fallback(self):
        self.case['scores']['f0.py']['packet_sha256'] = '3' * 64
        self.write_cache()
        with self.assertRaisesRegex(ValueError, 'packet differs'):
            self.pipeline().score(self.inp, self.prior)

    def test_wrong_cache_case_input_identity_rejected(self):
        self.case['input_content_sha256'] = '4' * 64
        self.write_cache()
        with self.assertRaisesRegex(ValueError, 'input identity'):
            self.pipeline().score(self.inp, self.prior)

    def test_cached_token_count_is_verified_against_current_prompt(self):
        self.case['scores']['f0.py']['input_tokens'] = 2
        self.write_cache()
        with self.assertRaisesRegex(ValueError, 'token count differs'):
            self.pipeline().score(self.inp, self.prior)

    def test_distilled_joint_and_explicit_fresh_diagnostic_never_read_cache(self):
        class ForbiddenCache:
            def lookup(self, *args):
                raise AssertionError('Original joint cache must not be used')

        for distilled, fresh_joint in ((True, False), (False, True)):
            with self.subTest(distilled=distilled, fresh_joint=fresh_joint):
                pipe = self.pipeline(distilled=distilled, fresh_joint=fresh_joint)
                pipe.original_joint_cache = ForbiddenCache()
                result = pipe.score(self.inp, self.prior)
                self.assertEqual(result['joint_counts'], {'reused': 0, 'fresh': 2})
                self.assertTrue(all(value['scoring_mode'] == 'fresh_joint' for value in result['joint_scores']))


if __name__ == '__main__':
    unittest.main()
