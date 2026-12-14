"""Parallel audit keeps frozen sample order and protects historical evidence."""
from collections import Counter
from concurrent.futures import Future
import importlib.util
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'agentless_parallel_audit', PROJECT / 'scripts/analysis/audit_agentless.py')
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


class AgentlessParallelAuditTests(unittest.TestCase):
    def test_out_of_order_workers_keep_failure_denominator_and_sample_order(self):
        rows = [
            {'position': 1, 'status': 'ok', 'metrics': audit.independent_metrics(['a.py'], ['a.py']),
             'missing_gold': []},
            {'position': 2, 'status': 'failed', 'repository': 'org/repo', 'issue_id': 2,
             'error_type': 'SampleFailure', 'error': 'budget'},
            {'position': 3, 'status': 'ok', 'metrics': audit.independent_metrics(['x.py', 'a.py'], ['a.py']),
             'missing_gold': []},
        ]
        def submit(function, job):
            position, _, record = job
            future = Future()
            future.set_result((position, (record, Counter(calls=position), Counter(checked=1))))
            return future

        completed = []
        with patch.object(audit, 'ProcessPoolExecutor') as executor, \
                patch.object(audit, 'as_completed', side_effect=lambda values: reversed(list(values))):
            executor.return_value.__enter__.return_value.submit.side_effect = submit
            rebuilt, usage, counts = audit.audit_cases(
                PROJECT, PROJECT, {}, {}, {}, [{}, {}, {}], rows, workers=3,
                progress=lambda total, position: completed.append(position))
        self.assertEqual(completed, [3, 2, 1])
        self.assertEqual(rebuilt, rows)
        self.assertEqual(usage['calls'], 6)
        self.assertEqual(counts['checked'], 3)
        result = audit.aggregate_results(rebuilt, 10, 3)
        self.assertEqual(result['failed_samples'], 1)
        self.assertEqual(result['metrics']['MAP@10'], .5)

    def test_worker_error_is_propagated_without_an_aggregate_result(self):
        future = Future()
        future.set_exception(ValueError('Altered source snapshot'))
        with patch.object(audit, 'ProcessPoolExecutor') as executor:
            executor.return_value.__enter__.return_value.submit.return_value = future
            with self.assertRaisesRegex(ValueError, 'Altered source snapshot'):
                audit.audit_cases(PROJECT, PROJECT, {}, {}, {}, [{}], [{'position': 1}], workers=2)

    def test_verification_output_cannot_overwrite_root_case_or_source_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for relative in ['summary.json', 'provenance.json', 'samples.json',
                             'selection.json', 'effective_config.json',
                             'cases/0001/result.json', 'implementation/agentless_core.py']:
                with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, 'overwrite'):
                    audit.audit(PROJECT, folder, verification_output=folder / relative)
            self.assertEqual(list(folder.iterdir()), [])

    def test_parallel_artifact_hashing_covers_the_same_files_and_detects_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name in ['provenance.json', 'summary.json', 'samples.json',
                         'selection.json', 'effective_config.json']:
                audit.write_json(folder / name, {})
            case = folder / 'cases/0001'
            case.mkdir(parents=True)
            audit.write_json(case / 'result.json', {'ranking': ['a.py']})
            expected = audit.artifact_checksums(folder)
            self.assertEqual(audit.artifact_checksums(folder, workers=3), expected)
            audit.write_json(case / 'result.json', {'ranking': ['b.py']})
            changed = audit.artifact_checksums(folder, workers=3)
            self.assertNotEqual(changed['cases/0001/result.json'], expected['cases/0001/result.json'])


if __name__ == '__main__':
    unittest.main()
