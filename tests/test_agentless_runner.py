"""Pipeline, smoke-gate and resume checks without real model inference."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / '.runtime/agentless-deps'), str(PROJECT / 'src')]
from bug_localization.agentless import check_smoke, localize, protocol_identity
from bug_localization.agentless_runtime import LocalGenerator, SampleFailure, validate_gpu_policy
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file


class GPUExecutionPolicyTests(unittest.TestCase):
    def test_rejects_flash_attention_on_build_without_cuda_flash_support(self):
        manifest = {'model_layers': 37, 'gpu_layers': 99, 'gpu_only': True,
                    'cuda_visible_devices': '0', 'flash_attention': False,
                    'kv_cache': 'F16', 'max_graph_splits': 2,
                    'command': ['llama-server', '-fa', 'off', '--cache-type-k', 'f16',
                                '--cache-type-v', 'f16']}
        validate_gpu_policy(manifest, {'device': 'cuda:1'})
        for change in [{'flash_attention': True}, {'kv_cache': 'Q8_0'},
                       {'max_graph_splits': 74}, {'gpu_layers': 0},
                       {'command': ['llama-server', '-fa', 'on']}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_gpu_policy(dict(manifest, **change), {'device': 'cuda:1'})
        with self.assertRaises(ValueError):
            validate_gpu_policy(manifest, {'device': 'cpu'})


class MinimalAuthor:
    file_prompt = 'Issue: {problem_statement}\nFiles:\n{structure}'
    irrelevant_prompt = 'Issue: {problem_statement}\nIrrelevant in:\n{structure}'
    system_prompt = 'You are a helpful assistant.'

    @staticmethod
    def parse_python_file(path, code):
        return [], [], code.splitlines()

    @staticmethod
    def show_project_structure(tree):
        def paths(node, prefix=''):
            for name, value in node.items():
                current = prefix + name
                if name.endswith('.py'):
                    yield current
                else:
                    yield from paths(value, current + '/')
        return '\n'.join(paths(tree))


class Responses:
    def __init__(self, files, irrelevant):
        self.responses = {'files': files, 'irrelevant': irrelevant}
        self.calls = 0
        self.seen = []

    def complete(self, messages, stage):
        self.calls += 1
        self.seen.append((stage, deepcopy(messages)))
        return self.responses[stage]


class Retrieval:
    def __init__(self, ranking=None, error=None):
        self.ranking = ranking or []
        self.error = error
        self.seen = []

    def retrieve(self, query, chunks):
        self.seen.append((query, deepcopy(chunks)))
        if self.error:
            raise self.error
        return list(self.ranking), {'ranking': list(self.ranking)}


class AgentlessFlowTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.case = Path(self.tmp.name)
        self.config = {'chunk_tokens': 512, 'chunk_overlap': 0, 'combine_top_n': 3}
        self.docs = [{'file_path': f'pkg/{name}.py', 'content': f'{name} = 1\n',
                      'gold_files': ['SECRET_GOLD.py'], 'patch': 'SECRET_FUTURE_PATCH'}
                     for name in ('a', 'b', 'c', 'd', 'e', 'f')]

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def chunks(documents, **kwargs):
        return [{'file_path': d['file_path'], 'text': d['content'], 'chunk_id': d['file_path']}
                for d in documents]

    def run_flow(self, generator, embedder, chunks=None):
        with patch('bug_localization.agentless.build_chunks', side_effect=chunks or self.chunks):
            return localize('original body only', self.docs, MinimalAuthor(), generator,
                            embedder, self.case, self.config)

    def test_both_branches_merge_votes_without_padding_or_label_input(self):
        generator = Responses('```\npkg/b.py\npkg/a.py\npkg/c.py\npkg/f.py\n```', '```\n```')
        embedder = Retrieval(['pkg/a.py', 'pkg/d.py', 'pkg/e.py', 'pkg/f.py'])
        result = self.run_flow(generator, embedder)
        self.assertEqual([stage for stage, _ in generator.seen], ['files', 'irrelevant'])
        self.assertEqual(result['ranking'], ['pkg/a.py', 'pkg/b.py', 'pkg/c.py', 'pkg/d.py', 'pkg/e.py'])
        self.assertEqual(result['model_calls'], 2)
        self.assertEqual(embedder.seen[0][0], 'original body only')
        for forbidden in ('SECRET_GOLD', 'SECRET_FUTURE_PATCH'):
            self.assertNotIn(forbidden, json.dumps(generator.seen))
            self.assertNotIn(forbidden, json.dumps(embedder.seen))
        self.assertEqual(len(result['ranking']), 5)
        self.assertTrue((self.case / 'file_localization.json').is_file())
        self.assertTrue((self.case / 'irrelevant.json').is_file())
        self.assertTrue((self.case / 'retrieval.json').is_file())

    def test_empty_prediction_does_not_skip_retrieval_branch(self):
        generator = Responses('```\nnonexistent.py\n```', '```\n```')
        embedder = Retrieval(['pkg/d.py', 'pkg/a.py'])
        result = self.run_flow(generator, embedder)
        self.assertEqual(result['model_ranking'], [])
        self.assertEqual(result['ranking'], ['pkg/d.py', 'pkg/a.py'])
        self.assertEqual(generator.calls, 2)
        self.assertEqual(len(embedder.seen), 1)

    def test_irrelevant_filter_only_limits_retrieval_branch(self):
        generator = Responses('pkg/a.py', 'pkg/a.py')
        embedder = Retrieval(['pkg/b.py'])
        result = self.run_flow(generator, embedder)
        self.assertNotIn('pkg/a.py', [c['file_path'] for c in embedder.seen[0][1]])
        self.assertEqual(result['ranking'], ['pkg/a.py', 'pkg/b.py'])

    def test_entire_pool_filtered_preserves_directory_prediction(self):
        generator = Responses('pkg/a.py', 'pkg/')
        embedder = Retrieval([])
        result = self.run_flow(generator, embedder)
        self.assertEqual(generator.calls, 2)
        self.assertEqual(embedder.seen, [('original body only', [])])
        self.assertEqual(result['model_ranking'], ['pkg/a.py'])
        self.assertEqual(result['retrieval_ranking'], [])
        self.assertEqual(result['ranking'], ['pkg/a.py'])
        self.assertEqual(result['retained_files'], 0)
        self.assertEqual(result['retrieval_chunks'], 0)

    def test_zero_chunks_preserves_directory_prediction(self):
        result = self.run_flow(Responses('pkg/a.py', '```\n```'), Retrieval(), chunks=lambda *a, **k: [])
        self.assertEqual(result['ranking'], ['pkg/a.py'])
        self.assertEqual(result['retrieval_chunks'], 0)

    def test_both_empty_branches_are_completed_zero_hit_prediction(self):
        result = self.run_flow(Responses('nonexistent.py', 'pkg/'), Retrieval())
        self.assertEqual(result['ranking'], [])
        self.assertEqual(result['model_ranking'], [])
        self.assertEqual(result['retrieval_ranking'], [])
        self.assertEqual(result['model_calls'], 2)

    def test_embedding_length_failure_and_corruption_have_different_scope(self):
        with self.assertRaises(SampleFailure):
            self.run_flow(Responses('pkg/a.py', '```\n```'),
                          Retrieval(error=ValueError('input exceeds 8192 tokens')))
        with self.assertRaisesRegex(ValueError, 'checksum') as caught:
            self.run_flow(Responses('pkg/a.py', '```\n```'),
                          Retrieval(error=ValueError('cache checksum mismatch')))
        self.assertNotIsInstance(caught.exception, SampleFailure)


class AgentlessRuntimeResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.case = Path(self.tmp.name)
        self.generator = LocalGenerator.__new__(LocalGenerator)
        self.generator.endpoint = 'http://127.0.0.1:9999'
        self.generator.model_alias = 'local-qwen'
        self.generator.config = {'max_context_tokens': 32768, 'seed': 42}
        self.generator.identity = {'model_sha256': 'frozen-model'}
        self.generator.start_case(self.case)
        self.messages = [{'role': 'user', 'content': 'body and source tree'}]
        self.response = {'choices': [{'finish_reason': 'stop', 'message': {'content': 'pkg/a.py'}}],
                         'usage': {'prompt_tokens': 3, 'completion_tokens': 2}}

    def tearDown(self):
        self.tmp.cleanup()

    def request(self, endpoint, route, payload, **kwargs):
        if route == '/apply-template':
            return {'prompt': 'frozen native template'}
        if route == '/tokenize':
            return {'tokens': [1, 2, 3]}
        if route == '/v1/chat/completions':
            return deepcopy(self.response)
        self.fail('Unexpected model route ' + route)

    def test_successful_request_replay_uses_no_inference(self):
        with patch('bug_localization.agentless_runtime.request_json', side_effect=self.request):
            self.assertEqual(self.generator.complete(self.messages, 'files'), 'pkg/a.py')
        self.generator.start_case(self.case)
        with patch('bug_localization.agentless_runtime.request_json', side_effect=AssertionError('must not call')):
            self.assertEqual(self.generator.complete(self.messages, 'files'), 'pkg/a.py')

    def test_tampered_cached_parsed_response_cannot_override_original_response(self):
        with patch('bug_localization.agentless_runtime.request_json', side_effect=self.request):
            self.generator.complete(self.messages, 'files')
        target = self.case / 'call_001.json'
        saved = json.loads(target.read_text())
        saved['response'] = 'pkg/injected.py'
        target.write_text(json.dumps(saved))
        self.generator.start_case(self.case)
        with patch('bug_localization.agentless_runtime.request_json', side_effect=AssertionError('must not call')):
            with self.assertRaises(ValueError):
                self.generator.complete(self.messages, 'files')

    def test_context_failure_is_committed_and_never_retried(self):
        self.generator.config['max_context_tokens'] = 100
        with patch('bug_localization.agentless_runtime.request_json', side_effect=self.request) as request:
            with self.assertRaisesRegex(SampleFailure, 'Context overflow'):
                self.generator.complete(self.messages, 'files')
            self.assertEqual(request.call_count, 2)
        self.generator.start_case(self.case)
        with patch('bug_localization.agentless_runtime.request_json', side_effect=AssertionError('must not call')):
            with self.assertRaisesRegex(SampleFailure, 'Context overflow'):
                self.generator.complete(self.messages, 'files')

    def test_connection_error_remains_retriable_infrastructure_failure(self):
        with patch('bug_localization.agentless_runtime.request_json', side_effect=ConnectionError('offline')):
            with self.assertRaises(ConnectionError):
                self.generator.complete(self.messages, 'files')
        saved = json.loads((self.case / 'call_001.json').read_text())
        self.assertEqual(saved['status'], 'infrastructure_error')
        self.generator.start_case(self.case)
        with patch('bug_localization.agentless_runtime.request_json', side_effect=self.request):
            self.assertEqual(self.generator.complete(self.messages, 'files'), 'pkg/a.py')
        self.assertEqual(len(list((self.case / 'interrupted_calls').glob('*.json'))), 1)


class AgentlessSmokeGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.identity = {'config': {'selection_manifest': 'full.json', 'smoke_selection_manifest': 'smoke.json',
                                    'seed': 42, 'embedding': {'dtype': 'bfloat16'}},
                         'selection_sha256': 'full-selection', 'generation': {'precision': 'Q4_K_M'},
                         'embedding': {'model': 'qwen'}, 'implementation': {'agentless.py': 'code-hash'}}
        self.smoke_identity = deepcopy(self.identity)
        self.smoke_identity['config']['selection_manifest'] = 'smoke.json'
        self.smoke_identity['selection_sha256'] = 'smoke-selection'
        self.provenance = {'identity': self.smoke_identity, 'identity_sha256': digest(self.smoke_identity)}
        self.verification = {'status': 'passed', 'complete': True, 'selected_samples': 6,
                             'successful': 6, 'failed': 0, 'pending': 0,
                             'identity_sha256': self.provenance['identity_sha256'],
                             'selection_sha256': 'smoke-selection'}
        self.summary = {'status': 'completed', 'selected_samples': 6, 'attempted_samples': 6,
                        'successful_samples': 6, 'failed_samples': 0, 'pending_samples': 0,
                        'identity_sha256': self.provenance['identity_sha256']}
        self.save()

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        for name, value in (('provenance', self.provenance), ('summary', self.summary),
                            ('samples', []), ('selection', {'selection_sha256': 'smoke-selection'}),
                            ('effective_config', {'agentless': self.smoke_identity['config']})):
            (self.folder / (name + '.json')).write_text(json.dumps(value))
        case = self.folder / 'cases/0001'
        case.mkdir(parents=True, exist_ok=True)
        (case / 'result.json').write_text(json.dumps({'ranking': ['pkg/a.py']}))
        artifacts = [self.folder / name for name in ('provenance.json', 'summary.json', 'samples.json',
                                                     'selection.json', 'effective_config.json')]
        artifacts.extend((self.folder / 'cases').rglob('*.json'))
        self.verification['artifact_sha256'] = {
            p.relative_to(self.folder).as_posix(): sha256_file(p) for p in artifacts}
        (self.folder / 'verification.json').write_text(json.dumps(self.verification))

    def test_selection_only_difference_is_allowed_but_model_or_code_is_not(self):
        self.assertEqual(protocol_identity(self.identity), protocol_identity(self.smoke_identity))
        self.assertEqual(check_smoke(self.folder, self.identity)['identity_sha256'], self.provenance['identity_sha256'])
        for section, key, value in [('generation', 'precision', 'BF16'),
                                    ('implementation', 'agentless.py', 'new-code'),
                                    ('embedding', 'model', 'changed-model')]:
            changed = deepcopy(self.identity)
            changed[section][key] = value
            with self.assertRaises(ValueError):
                check_smoke(self.folder, changed)

    def test_partial_or_failed_smoke_cannot_gate_full_run(self):
        for field, value in [('complete', False), ('successful', 5), ('failed', 1), ('status', 'partial_verified')]:
            old = self.verification[field]
            self.verification[field] = value
            self.save()
            with self.assertRaises(ValueError):
                check_smoke(self.folder, self.identity)
            self.verification[field] = old

    def test_smoke_gate_rejects_forged_matching_hash_strings(self):
        self.provenance['identity_sha256'] = self.verification['identity_sha256'] = 'forged'
        self.save()
        with self.assertRaises(ValueError):
            check_smoke(self.folder, self.identity)

    def test_smoke_gate_rejects_summary_inconsistent_with_audit(self):
        self.summary.update(status='completed_with_failures', successful_samples=5, failed_samples=1)
        self.save()
        with self.assertRaises(ValueError):
            check_smoke(self.folder, self.identity)

    def test_changed_artifact_after_audit_cannot_gate_full_run(self):
        (self.folder / 'cases/0001/result.json').write_text('{"ranking": ["changed.py"]}')
        with self.assertRaisesRegex(ValueError, 'artifacts changed'):
            check_smoke(self.folder, self.identity)

    def test_different_smoke_manifest_cannot_gate_full_run(self):
        self.smoke_identity['config']['selection_manifest'] = 'another-six.json'
        self.provenance['identity_sha256'] = digest(self.smoke_identity)
        self.verification['identity_sha256'] = self.provenance['identity_sha256']
        self.save()
        with self.assertRaises(ValueError):
            check_smoke(self.folder, self.identity)


if __name__ == '__main__':
    unittest.main()
