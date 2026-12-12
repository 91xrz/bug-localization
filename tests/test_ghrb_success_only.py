import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
spec = importlib.util.spec_from_file_location('ghrb_success_only', ROOT / 'scripts/analysis/report_ghrb_success_only.py')
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def ok(index, hit):
    return {'dataset_row': index, 'status': 'ok', **{
        f'metrics_at_{k}': report.ranking_metrics(['a' if hit else 'b'], ['a'], k) for k in (5, 10)}}


class SuccessfulOnlyTests(unittest.TestCase):
    def test_failures_excluded_but_valid_misses_stay(self):
        rows = [ok(0, True), ok(1, False), {'dataset_row': 2, 'status': 'failed'}]
        r = report.summarize({m: rows for m in report.METHODS}, 3, 'completed_with_failures', True)
        self.assertTrue(r['is_final'])
        self.assertEqual(r['methods']['rrl']['denominator'], 2)
        self.assertEqual(r['methods']['rrl']['metrics_at_10']['MAP@10'], .5)
        self.assertEqual(r['methods']['rrl']['excluded_failed_samples'], 1)

    def test_common_intersection_and_partial_state(self):
        r = report.summarize({'rrl': [ok(0, True), ok(1, False)],
            'igsil': [ok(1, True)], 'blagent': [ok(1, False)]}, 3, 'running', False)
        self.assertEqual(r['status'], 'partial')
        self.assertEqual(r['common_successful_samples']['dataset_rows'], [1])
        self.assertEqual(r['common_successful_samples']['methods']['rrl']['metrics_at_10']['MAP@10'], 0)
        self.assertEqual(r['methods']['igsil']['pending_samples'], 2)

    def test_zero_success_is_null_and_complete_requires_audit(self):
        rows = [{'dataset_row': 0, 'status': 'failed'}]
        r = report.summarize({m: rows for m in report.METHODS}, 1, 'completed_with_failures', False)
        self.assertIsNone(r['methods']['rrl']['metrics_at_10'])
        self.assertIsNone(r['common_successful_samples']['methods']['rrl']['metrics_at_10'])
        self.assertEqual(r['status'], 'awaiting_final_audit')
        self.assertFalse(r['is_final'])

    def test_success_record_without_terminal_marker_is_not_reportable(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            record = {'position': 1, 'status': 'ok'}
            with self.assertRaises(FileNotFoundError):
                report.terminal_payload(folder, 'rrl', record)

    def test_audited_completion_is_rejected_when_artifact_later_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            comparison = {'methods': {}}
            for method in report.METHODS:
                folder = run / method
                folder.mkdir()
                artifact = folder / 'samples.json'
                artifact.write_text('[]')
                seal = folder / 'independent_audit_artifacts.json'
                report.write_json(seal, {'samples.json': report.sha256_file(artifact)})
                comparison['methods'][method] = {'artifact_seal_sha256': report.sha256_file(seal)}
            report.verify_final_seals(run, comparison)
            (run / 'rrl/samples.json').write_text('[{}]')
            with self.assertRaisesRegex(ValueError, 'after the independent final audit'):
                report.verify_final_seals(run, comparison)

    def test_all_outcomes_present_but_running_controller_is_not_final(self):
        rows = [ok(0, True)]
        r = report.summarize({method: rows for method in report.METHODS}, 1, 'running', True)
        self.assertFalse(r['is_final'])


if __name__ == '__main__':
    unittest.main()
