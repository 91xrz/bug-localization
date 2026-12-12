import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('ghrb_controller', ROOT / 'scripts/experiments/control_ghrb_external.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


class GhrbControllerTests(unittest.TestCase):
    def test_full_authorization_requires_ghrb_134_and_selected_methods(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scope = {'full_run_authorized': True, 'dataset': 'ghrb_formatted',
                     'reports_per_method': 134, 'methods': ['rrl', 'igsil', 'blagent']}
            for change in ({'full_run_authorized': False}, {'dataset': 'bench4bl_formatted'},
                           {'reports_per_method': 133}, {'methods': ['rrl']}):
                (root / 'execution_scope.json').write_text(json.dumps({**scope, **change}))
                with self.assertRaisesRegex(ValueError, 'authorization'):
                    controller.validate_execution_scope(root, 'full', ['igsil'])
            (root / 'execution_scope.json').write_text(json.dumps(scope))
            controller.validate_execution_scope(root, 'full', ['igsil'])

    def test_smoke_gate_cannot_mix_matching_hashes_from_different_runs(self):
        expected = {'method': 'new-method', 'source': 'new-source', 'base': 'base'}
        mixed = [{'files_sha256': {'method': 'new-method', 'source': 'old-source', 'base': 'base'}},
                 {'files_sha256': {'method': 'old-method', 'source': 'new-source', 'base': 'base'}}]
        with self.assertRaisesRegex(ValueError, 'changed after smoke'):
            controller.require_matching_smoke_gate(mixed, expected, 'igsil')
        controller.require_matching_smoke_gate([*mixed, {'files_sha256': expected}], expected, 'igsil')

    def test_partial_or_wrong_report_cannot_pass_completion(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            entry = {'dataset_row': 113, 'repository': 'google/gson', 'issue_id': 'google_gson-2060', 'before_fix_sha': 'a' * 40}
            summary = {'status': 'completed', 'selected_samples': 1, 'attempted_samples': 1,
                       'pending_samples': 0, 'successful_samples': 1, 'failed_samples': 0}
            (folder / 'summary.json').write_text(json.dumps(summary))
            (folder / 'samples.json').write_text(json.dumps([{**entry, 'status': 'ok'}]))
            selection = {'samples': [entry]}
            self.assertEqual(controller.terminal_summary(folder / 'summary.json', selection), summary)
            (folder / 'samples.json').write_text(json.dumps([{**entry, 'before_fix_sha': 'b' * 40, 'status': 'ok'}]))
            with self.assertRaisesRegex(ValueError, 'shared selection'):
                controller.terminal_summary(folder / 'summary.json', selection)
            summary.update(status='running', attempted_samples=0, pending_samples=1)
            (folder / 'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'did not finish'):
                controller.terminal_summary(folder / 'summary.json', selection)

    def test_stop_handles_process_exit_race(self):
        class Process:
            pid = 1234
            def poll(self):
                return None
        with patch.object(controller.os, 'killpg', side_effect=ProcessLookupError):
            controller.stop(Process())


if __name__ == '__main__':
    unittest.main()
