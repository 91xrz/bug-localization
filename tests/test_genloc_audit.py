"""Replay actual runtime traces for successful and failed GenLoc outputs."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / p) for p in
               ('.runtime/genloc-deps', '.runtime/rrl-deps', '.runtime/igsil-deps', 'src')]
SPEC = importlib.util.spec_from_file_location(
    'audit_genloc', PROJECT / 'scripts/analysis/audit_genloc.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
from bug_localization.genloc import explore
from bug_localization.genloc_runtime import LocalToolGenerator
from bug_localization.genloc_tools import AuthorCode


class GenLocAuditTests(unittest.TestCase):
    def make_trace(self, folder, final_path, interrupt=False):
        author = AuthorCode()
        files = [{'filepath': 'pkg/fix.py', 'filename': 'fix.py', 'methods': []}]
        generator = LocalToolGenerator.__new__(LocalToolGenerator)
        generator.config = {'max_calls': 9, 'max_iterations': 9, 'max_new_tokens': 20,
                            'max_context_tokens': 100, 'seed': 42, 'temperature': 1.0}
        generator.endpoint = 'http://127.0.0.1:8101'
        generator.model_alias = 'genloc-test'
        generator.identity = {'model': 'fixed'}
        generator.start_case(folder)
        messages = [
            {'role': 'assistant', 'content': None, 'tool_calls': [{
                'id': 'call_1', 'type': 'function',
                'function': {'name': 'get_candidate_files', 'arguments': '{}'}}]},
            {'role': 'assistant', 'content': json.dumps({
                'analysis_of_the_bug_report': 'Inspected candidate paths.',
                'ranked_list': [{'file': final_path, 'justification': 'Relevant source.'}]})},
        ]
        replies = [{'choices': [{'finish_reason': 'tool_calls' if i == 0 else 'stop',
                                'message': message}],
                    'usage': {'prompt_tokens': 5, 'completion_tokens': 7}}
                   for i, message in enumerate(messages)]
        record = {'status': 'ok', 'model_calls': 2}
        if interrupt:
            with patch.object(generator, '_count_payload_tokens', return_value=(5, 'prompt')), \
                 patch('bug_localization.genloc_runtime.request_json', side_effect=ConnectionError('offline')):
                with self.assertRaises(ConnectionError):
                    explore('Broken behavior', files, ['pkg/fix.py'], author,
                            generator, folder, generator.config)
            generator.start_case(folder)
        with patch.object(generator, '_count_payload_tokens', return_value=(5, 'prompt')), \
             patch('bug_localization.genloc_runtime.request_json', side_effect=replies):
            try:
                explore('Broken behavior', files, ['pkg/fix.py'], author,
                        generator, folder, generator.config)
            except ValueError:
                record['status'] = 'failed'
        return author, files, generator, record

    def replay(self, folder, values):
        author, files, generator, record = values
        return audit.audit_calls(folder, 'Broken behavior', files, ['pkg/fix.py'],
                                 author, generator.config, generator.identity,
                                 record, generator.model_alias)

    def test_unknown_final_paths_remain_auditable_failures_without_normalization(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            values = self.make_trace(folder, 'missing.py')
            self.assertEqual(values[-1]['status'], 'failed')
            self.assertFalse((folder / 'normalization.json').exists())
            result = self.replay(folder, values)
            self.assertIsNone(result['ranking'])
            self.assertEqual(result['usage']['calls'], 2)
            values[-1]['status'] = 'ok'
            with self.assertRaisesRegex(ValueError, 'Malformed final output'):
                self.replay(folder, values)

    def test_success_requires_saved_normalization_matching_source_replay(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            values = self.make_trace(folder, 'pkg/fix.py')
            self.assertEqual(self.replay(folder, values)['ranking'], ['pkg/fix.py'])
            (folder / 'normalization.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'path recovery audit differs'):
                self.replay(folder, values)

    def test_infrastructure_retry_preserves_request_and_cannot_hide_sample_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            values = self.make_trace(folder, 'pkg/fix.py', interrupt=True)
            result = self.replay(folder, values)
            self.assertEqual(result['ranking'], ['pkg/fix.py'])
            self.assertEqual(result['usage']['calls'], 2)
            self.assertEqual(result['usage']['archived_infrastructure_attempts'], 1)
            attempt = folder / 'request_attempts/call_001/001.json'
            saved = json.loads(attempt.read_text())
            saved['failure_kind'] = 'sample'
            attempt.write_text(json.dumps(saved))
            with self.assertRaisesRegex(ValueError, 'sample failure was retried'):
                self.replay(folder, values)


if __name__ == '__main__':
    unittest.main()
