import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


class RrlGhrbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bug_localization import rrl_ghrb
        cls.module = rrl_ghrb

    def test_actual_full_134_and_smoke_use_body_once(self):
        config = self.module.read(ROOT / 'configs/experiments/rrl_full_ghrb_20261203.json')
        base = self.module.read(ROOT / config['base_config'])
        samples, selection = self.module.select_full(ROOT, config, base)
        self.assertEqual(len(samples), 134)
        self.assertEqual(base['query_fields'], ['body'])
        positions = self.module.subset_positions(ROOT / 'results/ghrb_external/20261203_v1/smoke_selection.json', selection)
        self.assertEqual(len(positions), 3)
        for sample in samples:
            row = sample['report']
            _, _, query = self.module.prepare_report(row, {**base, 'repository': row['repo_name'], 'issue_id': row['issue_id']})
            self.assertEqual(query, row['body'].strip())

    def test_frozen_call_tampering_rejected_even_when_result_unchanged(self):
        module = self.module
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            identity = {'position': 1, 'dataset_row': 0, 'repository': 'owner/repo', 'issue_id': 'bug-1',
                        'before_fix_sha': 'abc', 'query_sha256': 'q', 'labels_sha256': 'g'}
            row = {'repo_name': 'owner/repo', 'issue_id': 'bug-1', 'body': 'Title\nDescription',
                   'title': 'Title', 'updated_files': "['src/A.java']"}
            case = folder / 'cases/00001'
            attempt = case / 'attempts/first'
            attempt.mkdir(parents=True)
            inputs = attempt / 'inputs.json'
            module.write_json(inputs, {'candidates': [{'file_path': 'src/A.java'}], 'query': row['body']})
            module.write_json(attempt / 'call_001.json', {'request': {'messages': [{'content': row['body']}]}})
            metrics = module.ranking_metrics(['src/A.java'], ['src/A.java'], 10)
            payload = attempt / 'result.json'
            module.write_json(payload, {**identity, 'ranking': ['src/A.java'], 'metrics': metrics,
                                       'inputs_sha256': module.sha256_file(inputs)})
            record = {**identity, 'status': 'ok', 'metrics': metrics, 'missing_gold': []}
            module.complete_case(folder, case, record, payload)
            samples = [{'identity': identity, 'report': row}]
            self.assertEqual(module.recover_records(folder, samples), [record])
            module.write_json(attempt / 'call_001.json', {'request': {'messages': [{'content': 'changed'}]}})
            with self.assertRaisesRegex(ValueError, 'attempt artifact checksum'):
                module.recover_records(folder, samples)

    def test_body_only_protocol_rejects_repeated_title_without_hashing_model(self):
        module = self.module
        config = module.read(ROOT / 'configs/experiments/rrl_full_ghrb_20261203.json')
        base = module.read(ROOT / config['base_config'])
        with patch.object(module, 'sha256_file') as checksum:
            with self.assertRaisesRegex(ValueError, 'body-only'):
                module.verify_protocol(ROOT, config, {**base, 'query_fields': ['title', 'body']})
            checksum.assert_not_called()

    def test_unknown_cache_and_transport_errors_are_not_terminal_model_failures(self):
        module = self.module
        with tempfile.TemporaryDirectory() as directory:
            attempt = Path(directory)
            for error in (ValueError('RRL index stored content does not match its candidate file'),
                          ValueError('Embedding cache checksum mismatch'), RuntimeError('JVM died'),
                          ConnectionError('connection closed'), json.JSONDecodeError('invalid response', '', 0)):
                self.assertFalse(module.is_model_failure(error, attempt))
            self.assertTrue(module.is_model_failure(module.rrl.BudgetExceeded('context budget'), attempt))
            self.assertTrue(module.is_model_failure(ValueError('RRL did not produce a valid nonempty candidate-file ranking'), attempt))
            module.write_json(attempt / 'call_001.json', {'status': 'failed', 'error': 'HTTP server failed'})
            self.assertFalse(module.is_model_failure(ValueError('RRL model calls failed or exhausted output tokens; inspect the saved calls'), attempt))
            self.assertFalse(module.is_model_failure(module.rrl.BudgetExceeded('call budget after transport errors'), attempt))

    def test_lucene_infrastructure_failure_escapes_author_retry_but_bad_tool_arguments_do_not(self):
        module = self.module
        def search(*args, **kwargs):
            raise ValueError('Lucene index corrupted')
        with self.assertRaises(module.InfrastructureError):
            module.guarded_search(search, 'query')
        def bad_query(*args, **kwargs):
            raise ValueError('RRL BM25 query must be nonempty text')
        with self.assertRaises(ValueError):
            module.guarded_search(bad_query, '')


if __name__ == '__main__':
    unittest.main()
