import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bench4bl_controller', ROOT / 'scripts/experiments/control_bench4bl_external.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


def completed_fixture(folder):
    sample = {'dataset_row': 15, 'repository': 'Bench4BL/Commons_CSV', 'issue_id': 96, 'before_fix_sha': 'a' * 40}
    summary = {'status': 'completed', 'selected_samples': 1, 'attempted_samples': 1,
               'pending_samples': 0, 'successful_samples': 1, 'failed_samples': 0}
    (folder / 'summary.json').write_text(json.dumps(summary))
    (folder / 'samples.json').write_text(json.dumps([{**sample, 'status': 'ok'}]))
    return {'samples': [sample]}, summary


class ControllerTests(unittest.TestCase):
    def test_smoke_only_instruction_blocks_full_before_launch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'execution_scope.json').write_text(json.dumps({'full_run_authorized': False}))
            controller.validate_execution_scope(root, 'smoke')
            with self.assertRaisesRegex(ValueError, 'smoke only'):
                controller.validate_execution_scope(root, 'full')

    def test_completion_rejects_correct_counts_on_wrong_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            selection, _ = completed_fixture(root)
            self.assertEqual(controller.terminal_summary(root / 'summary.json', selection)['successful_samples'], 1)
            records = json.loads((root / 'samples.json').read_text())
            records[0]['before_fix_sha'] = 'b' * 40
            (root / 'samples.json').write_text(json.dumps(records))
            with self.assertRaisesRegex(ValueError, 'shared selection'):
                controller.terminal_summary(root / 'summary.json', selection)

    def test_partial_run_cannot_pass_terminal_gate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            selection, summary = completed_fixture(root)
            summary.update(status='running', pending_samples=1, attempted_samples=0)
            (root / 'summary.json').write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, 'did not finish'):
                controller.terminal_summary(root / 'summary.json', selection)

    def test_stop_handles_child_exit_between_poll_and_signal(self):
        class Exiting:
            pid = 1234
            def poll(self):
                return None
        with patch.object(controller.os, 'killpg', side_effect=ProcessLookupError):
            controller.stop(Exiting())


if __name__ == '__main__':
    unittest.main()
