"""LocAgent full-run recovery and provenance, without real model inference."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / '.runtime/locagent/upstream'
sys.path[:0] = [str(PROJECT / '.runtime/locagent/deps'),
               str(PROJECT / '.runtime/agentless-deps'), str(PROJECT / 'src')]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
from bug_localization import locagent as core
from bug_localization import locagent_full as full


def record():
    return {'instance_id': 'example__repo-1', 'repo': 'example/repo',
            'base_commit': 'a' * 40, 'problem_statement': 'A lookup returns the wrong value.',
            'source_path': '/unused/source', 'dataset_row_index': 0}


def prediction(name='example__repo-1', status='ok'):
    return {'instance_id': name, 'base_commit': 'a' * 40, 'status': status,
            'ranked_files': ['pkg/module.py'], 'ranked_modules': [], 'ranked_entities': [],
            'successful_trajectories': 2 if status == 'ok' else 1,
            'valid_trajectories': 2 if status == 'ok' else 1,
            'tool_calls': 1, 'tool_errors': 0, 'parse_errors': 0}


def response(content='```\npkg/module.py\n```\n<finish></finish>'):
    return {'id': 'fixture-response', 'object': 'chat.completion', 'created': 0,
            'model': 'local-test',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                         'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 2, 'completion_tokens': 10, 'total_tokens': 12}}


def model_manifest():
    return {'source_repository': 'czlll/Qwen2.5-Coder-7B-CL',
            'source_revision': 'a' * 40, 'source_files_sha256': {'model': 'b' * 64},
            'gguf_sha256': 'c' * 64, 'server_sha256': 'd' * 64,
            'model_alias': 'local-test', 'quantization': 'Q4_K_M',
            'context': 32768, 'slots': 1, 'cuda_visible_devices': '1',
            'gpu_layers_requested': 29, 'model_layers': 29, 'gpu_only': True,
            'flash_attention': False, 'kv_cache': 'F16', 'no_context_shift': True,
            'command': ['/fixture/server', '-c', '32768', '--no-context-shift'],
            'created_at': '2026-12-11T00:00:00+00:00', 'pid': 100}


class FullRunBoundaryTests(unittest.TestCase):
    def test_only_declared_value_errors_are_terminal_model_failures(self):
        for message in full.MODEL_FAILURE_PREFIXES:
            with self.subTest(message=message):
                self.assertTrue(full.is_model_failure(ValueError(message)))
                self.assertFalse(full.is_model_failure(RuntimeError(message)))
        for error in (ValueError('Source snapshot provenance or inventory mismatch'),
                      ValueError('Unexpected executable tool'),
                      HTTPError('http://127.0.0.1:1', 503, 'unavailable', {}, None),
                      URLError('connection refused'), TimeoutError('timed out'),
                      UnicodeEncodeError('utf-8', '\ud83d', 0, 1, 'surrogates not allowed')):
            with self.subTest(error=type(error).__name__):
                self.assertFalse(full.is_model_failure(error))

    def test_service_restart_preserves_immutable_identity(self):
        first = model_manifest()
        restarted = dict(first, created_at='2026-12-12T00:00:00+00:00', pid=200,
                         server_manifest='/new/session/server_manifest.json')
        first_config = {'seed': 42, 'num_samples': 2, 'server_manifest': 'session-a.json',
                        'inference_endpoint': 'http://127.0.0.1:8106'}
        second_config = dict(first_config, server_manifest='session-b.json')
        identity = {'model': full.stable_model_identity(first),
                    'config': full.protocol_config(first_config)}
        restarted_identity = {'model': full.stable_model_identity(restarted),
                              'config': full.protocol_config(second_config)}
        frozen = {'identity': identity, 'identity_sha256': full.digest(identity)}
        self.assertEqual(identity, restarted_identity)
        full.validate_existing_identity(frozen, restarted_identity)
        for key, value in (('gguf_sha256', 'e' * 64), ('context', 16384),
                           ('gpu_only', False), ('cuda_visible_devices', '0'),
                           ('command', ['/different/server'])):
            with self.subTest(key=key):
                changed = {'model': full.stable_model_identity(dict(restarted, **{key: value})),
                           'config': full.protocol_config(second_config)}
                with self.assertRaises(full.InfrastructureError):
                    full.validate_existing_identity(frozen, changed)
        for key, value in (('seed', 43), ('num_samples', 1),
                           ('inference_endpoint', 'http://127.0.0.1:8107')):
            with self.subTest(config=key), self.assertRaises(full.InfrastructureError):
                changed = {'model': identity['model'],
                           'config': full.protocol_config(dict(second_config, **{key: value}))}
                full.validate_existing_identity(frozen, changed)

    def test_resume_rejects_modified_or_forged_identity(self):
        identity = {'config': {'seed': 42}, 'implementation_sha256': {'runner': 'a' * 64}}
        frozen = {'identity': deepcopy(identity), 'identity_sha256': full.digest(identity)}
        full.validate_existing_identity(frozen, identity)
        for previous in (dict(frozen, identity_sha256='0' * 64),
                         dict(frozen, identity={'config': {'seed': 43}})):
            with self.subTest(previous=previous), self.assertRaises(full.InfrastructureError):
                full.validate_existing_identity(previous, identity)
        changed = deepcopy(identity)
        changed['implementation_sha256']['runner'] = 'b' * 64
        with self.assertRaises(full.InfrastructureError):
            full.validate_existing_identity(frozen, changed)

    def test_surrogates_roundtrip_and_cannot_alias_literal_escape_text(self):
        value = {'text': '真实文本 \ud83d tail', 'response': response('\udc00')}
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'record.json'
            full.write_json(path, value)
            self.assertEqual(full.read(path), value)
            self.assertEqual(full.digest(full.read(path)), full.digest(value))
            path.read_bytes().decode('utf-8')
            self.assertFalse(path.with_suffix('.json.tmp').exists())
        self.assertNotEqual(full.digest({'text': '\ud83d'}), full.digest({'text': r'\ud83d'}))
        normal = {'text': '中文 😀', 'number': 42}
        self.assertEqual(full.digest(normal), core.digest(normal))

    def test_pending_checkpoint_never_evaluates_or_exposes_partial_metrics(self):
        records = [dict(record(), instance_id=f'case-{i}') for i in range(4)]
        predictions = [prediction('case-0'), prediction('case-1', 'failed')]
        active = {'position': 3, 'instance_id': 'case-2'}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch.object(core, 'evaluate', side_effect=AssertionError('premature evaluation')) as evaluate, \
                    patch.object(core, 'read_jsonl', side_effect=AssertionError('premature gold read')) as read_gold:
                summary = full.checkpoint(output, records, predictions, 'identity', active=active)
            evaluate.assert_not_called()
            read_gold.assert_not_called()
            self.assertEqual((summary['selected_samples'], summary['attempted_samples'],
                              summary['successful_samples'], summary['failed_samples'],
                              summary['pending_samples']), (4, 2, 1, 1, 2))
            self.assertEqual(summary['requested_trajectories'], 8)
            self.assertEqual(summary['status'], 'running')
            self.assertFalse(summary['is_final'])
            self.assertIsNone(summary['metrics'])
            self.assertEqual(full.read(output / 'progress.json')['active'], active)
            self.assertFalse((output / 'evaluation.json').exists())
            self.assertEqual(core.read_jsonl(output / 'predictions.jsonl'), predictions)
            stopped = full.checkpoint(output, records, predictions, 'identity',
                                      stopped_error='service unavailable')
            self.assertEqual(stopped['status'], 'stopped')
            self.assertEqual(stopped['pending_samples'], 2)
            self.assertIsNone(stopped['metrics'])

    def test_completed_model_failures_remain_in_full_denominator(self):
        records = [dict(record(), instance_id=f'case-{i}') for i in range(2)]
        predictions = [prediction('case-0'), prediction('case-1', 'failed')]
        gold = [{'instance_id': r['instance_id'], 'gold_files': ['pkg/module.py']} for r in records]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            full.checkpoint(output, records, predictions[:1], 'identity')
            summary = full.checkpoint(output, records, predictions, 'identity')
            self.assertEqual(summary['status'], 'completed_with_failures')
            self.assertTrue(summary['is_final'])
            self.assertEqual(summary['pending_samples'], 0)
            self.assertEqual(core.read_jsonl(output / 'predictions.jsonl'), predictions)
            scored = core.evaluate(predictions, gold)
            self.assertEqual(scored['denominator'], 2)
            self.assertEqual(scored['metrics']['hit_at_1'], 0.5)
            self.assertEqual(scored['per_instance'][1]['ranked_files'], [])

    def terminal_fixture(self, output):
        folder = output / 'cases' / record()['instance_id']
        predicted = prediction()
        full.write_json(folder / 'prediction.json', predicted)
        evidence = folder / 'sample_00' / 'call_001.json'
        full.write_json(evidence, {'response': 'original model evidence'})
        inventory = {p.relative_to(output).as_posix(): full.sha256_file(p)
                     for p in (folder / 'prediction.json', evidence)}
        audit = {'status': 'passed', 'artifacts_sha256': inventory}
        full.write_json(folder / 'audit.json', audit)
        terminal = {key: record()[key] for key in ('instance_id', 'base_commit', 'dataset_row_index')}
        terminal.update(status='ok', identity_sha256='identity',
                        prediction_sha256=full.sha256_file(folder / 'prediction.json'),
                        audit_sha256=full.sha256_file(folder / 'audit.json'))
        return folder, terminal, evidence

    def test_verified_terminal_reuses_prediction_and_checks_identity(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder, terminal, _ = self.terminal_fixture(Path(temporary))
            self.assertEqual(full.verify_terminal(folder, terminal, record(), 'identity'), prediction())
            for key, value in (('instance_id', 'other'), ('base_commit', 'b' * 40),
                               ('dataset_row_index', 1), ('status', 'running'),
                               ('identity_sha256', 'other')):
                with self.subTest(key=key), self.assertRaises(full.InfrastructureError):
                    full.verify_terminal(folder, dict(terminal, **{key: value}), record(), 'identity')

    def test_terminal_rejects_modified_prediction_audit_and_raw_evidence(self):
        for target in ('prediction.json', 'audit.json', 'sample_00/call_001.json'):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as temporary:
                folder, terminal, _ = self.terminal_fixture(Path(temporary))
                with (folder / target).open('a') as handle:
                    handle.write(' ')
                with self.assertRaises(full.InfrastructureError):
                    full.verify_terminal(folder, terminal, record(), 'identity')

    def test_terminal_rejects_missing_or_untrusted_audit_inventory(self):
        for modification in ('failed-audit', 'empty-inventory', 'escaped-path', 'status-mismatch'):
            with self.subTest(modification=modification), tempfile.TemporaryDirectory() as temporary:
                output = Path(temporary) / 'run'
                folder, terminal, _ = self.terminal_fixture(output)
                audit = full.read(folder / 'audit.json')
                if modification == 'failed-audit':
                    audit['status'] = 'failed'
                elif modification == 'empty-inventory':
                    audit['artifacts_sha256'] = {}
                elif modification == 'escaped-path':
                    outside = Path(temporary) / 'outside.json'
                    full.write_json(outside, {'not': 'run evidence'})
                    audit['artifacts_sha256']['../outside.json'] = full.sha256_file(outside)
                else:
                    terminal['status'] = 'failed'
                full.write_json(folder / 'audit.json', audit)
                terminal['audit_sha256'] = full.sha256_file(folder / 'audit.json')
                with self.assertRaises(full.InfrastructureError):
                    full.verify_terminal(folder, terminal, record(), 'identity')


@unittest.skipUnless(UPSTREAM.exists() and (PROJECT / '.runtime/locagent/deps/litellm').exists(),
                     'Prepare pinned LocAgent checkout and isolated dependencies first')
class OriginalProtocolReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(UPSTREAM))
        from util.runtime import function_calling
        cls.tools = function_calling.get_tools(True, True, True, simple_desc=False)

    def setUp(self):
        self.model = core.LocalModel.__new__(core.LocalModel)
        self.model.endpoint, self.model.alias = 'http://127.0.0.1:1', 'local-test'
        self.model.config = {'temperature': 1.0, 'max_context_tokens': 32768,
                             'max_new_tokens': 2048, 'request_timeout': 7}
        self.messages = [{'role': 'system', 'content': 'Test'},
                         {'role': 'user', 'content': 'Locate the bug.'}]
        for name, replacement in (('write_json', full.write_json), ('digest', full.digest)):
            patcher = patch.object(core, name, replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def generate(self, path, reply=None):
        reply = response() if reply is None else reply
        with patch.object(core, 'request_json', side_effect=[{'prompt': 'fixture'}, {'tokens': [1, 2]}, reply]):
            full.ReplayModel(self.model).complete(self.messages, self.tools, path, seed=43)
        return full.read(path)

    def test_successful_response_is_replayed_without_model_or_network_access(self):
        with tempfile.TemporaryDirectory() as temporary:
            previous = Path(temporary) / 'previous'
            original = self.generate(previous / 'call_001.json')
            target = Path(temporary) / 'current' / 'call_001.json'
            replay = full.ReplayModel(self.model, previous)
            with patch.object(self.model, 'complete', side_effect=AssertionError('must not resample')) as generate:
                actual = replay.complete(self.messages, self.tools, target, seed=43)
            generate.assert_not_called()
            self.assertEqual(actual, original['server_response'])
            copied = full.read(target)
            self.assertEqual(copied.pop('replayed_from'), str(previous / 'call_001.json'))
            self.assertEqual(copied, original)
            self.assertIsNone(replay.infrastructure_error)

    def test_cache_rejects_payload_request_response_and_model_tampering(self):
        for mutation in ('payload', 'request-hash', 'response', 'response-hash', 'wrong-model', 'missing-response-hash'):
            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as temporary:
                previous = Path(temporary) / 'previous'
                saved = self.generate(previous / 'call_001.json')
                if mutation == 'payload':
                    saved['payload']['messages'][-1]['content'] = 'Different bug'
                    saved['request_sha256'] = full.digest(saved['payload'])
                elif mutation == 'request-hash':
                    saved['request_sha256'] = '0' * 64
                elif mutation == 'response':
                    saved['server_response']['choices'][0]['message']['content'] = 'Changed answer'
                elif mutation == 'response-hash':
                    saved['response_sha256'] = '0' * 64
                elif mutation == 'wrong-model':
                    saved['server_response']['model'] = 'different-model'
                    saved['response_sha256'] = full.digest(saved['server_response'])
                else:
                    del saved['response_sha256']
                full.write_json(previous / 'call_001.json', saved)
                replay = full.ReplayModel(self.model, previous)
                with patch.object(self.model, 'complete', side_effect=AssertionError('must not resample')) as generate:
                    with self.assertRaises((full.InfrastructureError, KeyError)):
                        replay.complete(self.messages, self.tools, Path(temporary) / 'new' / 'call_001.json', 43)
                generate.assert_not_called()
                self.assertIsNotNone(replay.infrastructure_error)

    def test_cache_rejects_changed_seed_or_history_even_when_prior_response_is_valid(self):
        with tempfile.TemporaryDirectory() as temporary:
            previous = Path(temporary) / 'previous'
            self.generate(previous / 'call_001.json')
            changed = deepcopy(self.messages)
            changed[-1]['content'] = 'Another report'
            for messages, seed in ((self.messages, 44), (changed, 43)):
                with self.subTest(seed=seed), patch.object(self.model, 'complete') as generate:
                    replay = full.ReplayModel(self.model, previous)
                    with self.assertRaises(full.InfrastructureError):
                        replay.complete(messages, self.tools, Path(temporary) / 'new' / 'call_001.json', seed)
                    generate.assert_not_called()
                    self.assertIsNotNone(replay.infrastructure_error)

    def test_interrupted_request_is_retried_only_without_a_completed_response(self):
        for completed_response in (False, True):
            with self.subTest(completed_response=completed_response), tempfile.TemporaryDirectory() as temporary:
                previous = Path(temporary) / 'previous'
                saved = self.generate(previous / 'call_001.json')
                saved['status'] = 'running'
                if not completed_response:
                    for key in ('server_response', 'response_sha256'):
                        saved.pop(key)
                full.write_json(previous / 'call_001.json', saved)
                replay = full.ReplayModel(self.model, previous)
                target = Path(temporary) / 'new' / 'call_001.json'
                with patch.object(core, 'request_json', side_effect=[{'prompt': 'fixture'}, {'tokens': [1, 2]}, response()]) as request:
                    if completed_response:
                        with self.assertRaises(full.InfrastructureError):
                            replay.complete(self.messages, self.tools, target, 43)
                        request.assert_not_called()
                        self.assertIsNotNone(replay.infrastructure_error)
                    else:
                        self.assertEqual(replay.complete(self.messages, self.tools, target, 43), response())
                        self.assertEqual(request.call_count, 3)
                        self.assertEqual(full.read(target)['status'], 'ok')
                        self.assertIsNone(replay.infrastructure_error)
                self.assertEqual(full.read(previous / 'call_001.json'), saved)

    def test_unclassified_cache_metadata_is_never_resampled(self):
        variants = ({'status': 'unknown'}, {'status': 'failed'},
                    {'status': 'failed', 'failure_kind': 'unknown'})
        for metadata in variants:
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as temporary:
                previous = Path(temporary) / 'previous'
                saved = self.generate(previous / 'call_001.json')
                for key in ('server_response', 'response_sha256'):
                    saved.pop(key)
                saved.update(metadata, error_type='ValueError', error='Context overflow: interrupted before classification')
                full.write_json(previous / 'call_001.json', saved)
                replay = full.ReplayModel(self.model, previous)
                target = Path(temporary) / 'new' / 'call_001.json'
                with patch.object(self.model, 'complete', side_effect=AssertionError('unclassified cache was resampled')) as generate:
                    with self.assertRaises(full.InfrastructureError):
                        replay.complete(self.messages, self.tools, target, 43)
                generate.assert_not_called()
                self.assertIsNotNone(replay.infrastructure_error)

    def test_terminal_context_and_length_failures_are_replayed_without_resampling(self):
        for kind in ('context', 'length'):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as temporary:
                previous = Path(temporary) / 'previous'
                path = previous / 'call_001.json'
                truncated = response('unfinished')
                truncated['choices'][0]['finish_reason'] = 'length'
                replies = ([{'prompt': 'fixture'}, {'tokens': list(range(32768))}]
                           if kind == 'context' else [{'prompt': 'fixture'}, {'tokens': [1, 2]}, truncated])
                with patch.object(core, 'request_json', side_effect=replies):
                    with self.assertRaises(ValueError):
                        full.ReplayModel(self.model).complete(self.messages, self.tools, path, 43)
                original = full.read(path)
                self.assertEqual(original['failure_kind'], 'model')
                replay = full.ReplayModel(self.model, previous)
                target = Path(temporary) / 'new' / path.name
                with patch.object(self.model, 'complete') as generate:
                    with self.assertRaises(ValueError) as caught:
                        replay.complete(self.messages, self.tools, target, 43)
                generate.assert_not_called()
                self.assertTrue(full.is_model_failure(caught.exception))
                self.assertEqual(full.read(target)['error'], original['error'])
                self.assertEqual(full.read(target)['failure_kind'], 'model')
                self.assertIsNone(replay.infrastructure_error)

    def test_real_trajectory_resume_replays_prefix_and_retries_only_interrupted_call(self):
        tool_reply = response('<function=get_entity_contents>\n<parameter=entity_names>["pkg/module.py"]</parameter>\n</function>')
        operations = Mock()
        operations.get_entity_contents.return_value = 'def lookup(): return 1'
        config = {'max_steps': 3, 'seed': 42}
        with tempfile.TemporaryDirectory() as temporary:
            old = Path(temporary) / 'attempt_0000'
            interrupted = full.ReplayModel(self.model)
            responses = [{'prompt': 'fixture'}, {'tokens': [1, 2]}, tool_reply,
                         {'prompt': 'fixture'}, {'tokens': [1, 2]}, URLError('connection lost')]
            with patch.object(core, 'request_json', side_effect=responses):
                result = core.trajectory(record(), operations, interrupted, config, old, 0)
            self.assertEqual(result['status'], 'failed')
            self.assertIsNotNone(interrupted.infrastructure_error)
            self.assertEqual(full.read(old / 'call_002.json')['failure_kind'], 'infrastructure')
            original_first = full.read(old / 'call_001.json')
            resumed = full.ReplayModel(self.model, old)
            new = Path(temporary) / 'attempt_0001'
            with patch.object(core, 'request_json', side_effect=[{'prompt': 'fixture'}, {'tokens': [1, 2]}, response()]) as request:
                result = core.trajectory(record(), operations, resumed, config, new, 0)
            self.assertEqual(result['status'], 'ok')
            self.assertEqual(result['steps'], 2)
            self.assertEqual(request.call_count, 3)
            self.assertIsNone(resumed.infrastructure_error)
            replayed = full.read(new / 'call_001.json')
            self.assertEqual(replayed.pop('replayed_from'), str(old / 'call_001.json'))
            self.assertEqual(replayed, original_first)
            self.assertEqual(full.read(old / 'call_002.json')['payload'], full.read(new / 'call_002.json')['payload'])

    def test_http_failure_cannot_be_committed_after_core_swallows_it(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            config = {'num_samples': 2, 'max_steps': 20, 'seed': 42}
            error = HTTPError('http://127.0.0.1:1', 503, 'unavailable', {}, None)
            with patch.object(core, 'prepare_issue', return_value=(Mock(), {'graph': 'fixture'})), \
                    patch.object(core, 'request_json', side_effect=[{'prompt': 'fixture'}, {'tokens': [1, 2]}, error]):
                with self.assertRaisesRegex(full.InfrastructureError, 'HTTPError'):
                    full.case_worker(PROJECT, output, record(), config, self.model)
            folder = output / 'cases' / record()['instance_id']
            attempt = folder / 'attempts' / 'sample_00' / 'attempt_0000'
            self.assertEqual(full.read(attempt / 'trajectory.json')['status'], 'failed')
            self.assertEqual(full.read(attempt / 'call_001.json')['failure_kind'], 'infrastructure')
            self.assertTrue((folder / 'worker_error.json').exists())
            self.assertFalse((folder / 'sample_00').exists())
            self.assertFalse((folder / 'prediction.json').exists())
            self.assertFalse((folder / 'terminal.json').exists())

    def test_completed_samples_are_not_rerun_when_finishing_an_interrupted_case(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            folder = output / 'cases' / record()['instance_id']
            for sample, status in ((0, 'ok'), (1, 'failed')):
                full.write_json(folder / f'sample_{sample:02d}' / 'trajectory.json',
                                {'sample': sample, 'status': status,
                                 'final_output': 'pkg/module.py' if status == 'ok' else '',
                                 'error': None if status == 'ok' else full.MODEL_FAILURE_PREFIXES[0] + ' too long',
                                 'tool_calls': [], 'steps': 1})
            parser = SimpleNamespace(
                get_loc_results_from_raw_outputs=Mock(return_value=([['pkg/module.py']], [[]], [[]])),
                merge_sample_locations=Mock(return_value=(['pkg/module.py'], [], [])))
            with patch.object(core, 'prepare_issue', return_value=(Mock(), {'graph': 'fixture'})), \
                    patch.object(core, 'trajectory', side_effect=AssertionError('terminal samples must not rerun')) as trajectory, \
                    patch.object(self.model, 'complete') as generate, \
                    patch.dict(sys.modules, {'util.process_output': parser}):
                full.case_worker(PROJECT, output, record(), {'num_samples': 2}, self.model)
            trajectory.assert_not_called()
            generate.assert_not_called()
            saved = full.read(folder / 'prediction.json')
            self.assertEqual(saved['status'], 'failed')
            self.assertEqual(saved['successful_trajectories'], 1)
            self.assertEqual(saved['valid_trajectories'], 1)
            self.assertFalse((folder / 'attempts').exists())

    def test_surrogate_response_survives_recording_and_cached_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            previous = Path(temporary) / 'previous'
            original = self.generate(previous / 'call_001.json', response('text \ud83d tail'))
            target = Path(temporary) / 'new' / 'call_001.json'
            replay = full.ReplayModel(self.model, previous)
            with patch.object(self.model, 'complete', side_effect=AssertionError('must not resample')):
                result = replay.complete(self.messages, self.tools, target, 43)
            self.assertEqual(result['choices'][0]['message']['content'], 'text \ud83d tail')
            self.assertEqual(full.read(target)['response_sha256'], original['response_sha256'])
            self.assertIsNone(replay.infrastructure_error)


if __name__ == '__main__':
    unittest.main()
