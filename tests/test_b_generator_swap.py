import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization import b_generator_swap as swap


class TokenList(list):
    def tolist(self):
        return list(self)


class FakeGenerator:
    def __init__(self, length=10):
        self.settings = copy.deepcopy(swap.SETTINGS)
        self.identity = {'protocol': 'test', 'generation_settings': self.settings, 'model_files_sha256': {'model': 'hash'}}
        self.tokenize = Mock(return_value={'input_ids': [TokenList(range(length))]})
        self.complete = Mock(return_value={'raw': json.dumps({'conflict': 'conflict', 'context': 'context',
            'functionality': 'function', 'logic': 'logic'}), 'finished': True,
            'output_token_ids': [42, 2], 'output_tokens': 2})


class GeneratorTests(unittest.TestCase):
    SAMPLE = {'position': 1, 'dataset_row': 0, 'repository': 'example/project',
              'issue_id': 12, 'before_fix_sha': 'a' * 40, 'query_sha256': 'query', 'labels_sha256': 'labels'}

    def test_native_mistral_template_has_one_bos_and_preserves_semantic_prompt(self):
        from transformers import AutoTokenizer
        generator = swap.NativeGenerator.__new__(swap.NativeGenerator)
        generator.tokenizer = AutoTokenizer.from_pretrained(PROJECT / 'models/Mistral-7B-Instruct-v0.3',
                                                            local_files_only=True, trust_remote_code=False)
        payload = {'original_report': '空字符串触发解析失败'}
        inputs = generator.tokenize(payload)
        ids = inputs['input_ids'][0].tolist()
        self.assertEqual(ids[0], generator.tokenizer.bos_token_id)
        self.assertNotEqual(ids[1], generator.tokenizer.bos_token_id)
        rendered = generator.tokenizer.decode(ids)
        self.assertIn(swap.PROMPT_DIRECT, rendered)
        self.assertIn(json.dumps(payload, ensure_ascii=False), rendered)

    def test_resume_validates_record_payload_and_preserves_exact_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generator = FakeGenerator()
            record = swap.generate_one(generator, folder, self.SAMPLE, 'report 中文')
            self.assertEqual(record['query'], 'context\nfunction\nlogic')
            self.assertEqual(record['sample'], self.SAMPLE)
            self.assertEqual(record['original_report_sha256'], swap.report_sha('report 中文'))
            self.assertEqual(record, swap.generate_one(generator, folder, self.SAMPLE, 'report 中文'))
            self.assertEqual(generator.complete.call_count, 1)
            with self.assertRaisesRegex(ValueError, 'identity/payload'):
                swap.generate_one(generator, folder, self.SAMPLE, 'changed report')

    def test_tampered_record_or_response_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generator = FakeGenerator()
            record = swap.generate_one(generator, folder, self.SAMPLE, 'report')
            response = folder / record['attempt'] / 'response.json'
            response.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'attempt checksum'):
                swap.generate_one(generator, folder, self.SAMPLE, 'report')
            (folder / 'generation/0001.json').write_text('{}')
            with self.assertRaisesRegex(ValueError, 'record checksum'):
                swap.generate_one(generator, folder, self.SAMPLE, 'report')

    def test_input_budget_failure_never_loads_or_calls_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            generator = FakeGenerator(length=16385)
            record = swap.generate_one(generator, Path(tmp), self.SAMPLE, 'report')
            self.assertEqual(record['status'], 'failed')
            self.assertEqual(record['error_type'], 'InputTooLong')
            self.assertFalse(generator.complete.called)
            self.assertEqual(record['query'], '')

    def test_only_output_truncation_or_schema_failure_becomes_terminal(self):
        for response, expected in [({'raw': '{', 'finished': False}, 'TruncatedOutput'),
                                   ({'raw': '{}', 'finished': True}, 'HypothesisSchemaError')]:
            with self.subTest(expected=expected), tempfile.TemporaryDirectory() as tmp:
                generator = FakeGenerator()
                generator.complete.return_value.update(response)
                record = swap.generate_one(generator, Path(tmp), self.SAMPLE, 'report')
                self.assertEqual(record['status'], 'failed')
                self.assertEqual(record['error_type'], expected)
                self.assertTrue(record['generation_error'])
                self.assertEqual(record['query'], '')
                self.assertEqual(record['hypothesis'], dict.fromkeys(swap.FIELDS, ''))

    def test_runtime_and_unknown_errors_remain_pending(self):
        for error in (RuntimeError('CUDA out of memory'), ValueError('unexpected runtime error')):
            with self.subTest(error=repr(error)), tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                generator = FakeGenerator()
                generator.complete.side_effect = error
                with self.assertRaises(type(error)):
                    swap.generate_one(generator, folder, self.SAMPLE, 'report')
                self.assertFalse((folder / 'generation/0001.json').exists())
                self.assertFalse((folder / 'generation/0001.sha256').exists())
                self.assertEqual(swap.read(folder / 'attempts/0001/0001/infrastructure_error.json')['status'], 'pending')

    def test_uncommitted_record_is_preserved_in_a_new_attempt(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / 'generation').mkdir()
            (folder / 'generation/0001.json').write_text('{"interrupted":true}')
            generator = FakeGenerator()
            result = swap.generate_one(generator, folder, self.SAMPLE, 'report')
            self.assertEqual(result['status'], 'ok')
            self.assertEqual((folder / result['attempt'] / 'previous_uncommitted_record.json').read_text(),
                             '{"interrupted":true}')

    def test_config_and_position_changes_fail_explicitly(self):
        self.assertEqual(swap.parse_positions('3,1', 4), [1, 3])
        for value in ('1,1', '0', '5', ''):
            with self.assertRaises(ValueError):
                swap.parse_positions(value, 4)
        with self.assertRaisesRegex(ValueError, 'frozen'):
            swap.generation_settings({**swap.SETTINGS, 'repetition_penalty': 1.1})


if __name__ == '__main__':
    unittest.main()
