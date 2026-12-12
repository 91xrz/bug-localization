import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
spec = importlib.util.spec_from_file_location('external_audit_test', ROOT / 'scripts/analysis/audit_bench4bl_external.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ExternalAuditTests(unittest.TestCase):
    def test_failed_reports_are_zero_and_at5_does_not_inherit_rank6_hit(self):
        ranking = [f'Wrong{i}.java' for i in range(5)] + ['Gold.java']
        rows = [{'status': 'ok', 'metrics_at_5': audit.ranking_metrics(ranking, ['Gold.java'], 5),
                 'metrics_at_10': audit.ranking_metrics(ranking, ['Gold.java'], 10)}, {'status': 'failed'}]
        self.assertEqual(audit.metric_table(rows, 2, 5)['MAP@5'], 0)
        self.assertAlmostEqual(audit.metric_table(rows, 2, 10)['MAP@10'], 1 / 12)
        self.assertEqual(audit.metric_table(rows, 2, 10)['Top-10'], .5)

    def test_completion_required_and_payload_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            case = folder / 'cases/00001'
            attempt = case / 'attempts/one'
            attempt.mkdir(parents=True)
            identity = {'position': 1, 'dataset_row': 0, 'repository': 'Repo', 'issue_id': 1, 'before_fix_sha': 'abc'}
            record = {**identity, 'status': 'failed'}
            payload = attempt / 'error.json'
            audit.write_json(payload, {**identity, 'error': 'model budget'})
            with self.assertRaises(FileNotFoundError):
                audit.terminal_payload(folder, 'rrl', record, {})
            audit.write_json(case / 'completion.json', {'record': record,
                'payload_file': payload.relative_to(folder).as_posix(), 'payload_sha256': audit.sha256_file(payload)})
            audit.terminal_payload(folder, 'rrl', record, {})
            audit.write_json(payload, {**identity, 'error': 'changed'})
            with self.assertRaisesRegex(ValueError, 'checksum'):
                audit.terminal_payload(folder, 'rrl', record, {})

    def test_incomplete_method_refuses_fabricated_final_summary(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            folder = run / 'rrl'
            folder.mkdir()
            audit.write_json(folder / 'samples.json', [])
            audit.write_json(folder / 'summary.json', {'status': 'completed', 'pending_samples': 0})
            selection = {'samples': [{'dataset_row': 0}]}
            with self.assertRaisesRegex(ValueError, 'Missing/duplicate'):
                audit.audit_method(run, 'full', 'rrl', {}, [], selection, selection)

    def test_source_checksum_and_infrastructure_failure_are_rejected(self):
        original = [{'file_path': 'A.java', 'sha256': 'original', 'utf8_sha256': 'normalized'}]
        audit.verify_inventory(original, original, normalized=True)
        with self.assertRaisesRegex(ValueError, 'original source'):
            audit.verify_inventory([{'file_path': 'A.java', 'sha256': 'changed'}], original)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'error.json'
            failure = {'error_type': 'ValueError', 'error': 'Embedding cache checksum mismatch'}
            with self.assertRaisesRegex(ValueError, 'Unknown RRL'):
                audit.verify_method_failure('rrl', failure, path, [])
            failure = {'error_type': 'MethodFailure', 'error': 'invalid ranking'}
            audit.verify_method_failure('igsil', failure, path, [])
            audit.write_json(path.parent / 'infrastructure_error.json', {'state': 'pending'})
            with self.assertRaisesRegex(ValueError, 'Infrastructure failure'):
                audit.verify_method_failure('igsil', failure, path, [])


if __name__ == '__main__':
    unittest.main()
