import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'scripts/experiments'))
import finish_genloc_seed43 as finalizer
import control_genloc_full_swe as controller


class StopAfterSeed43Tests(unittest.TestCase):
    def fixture(self, directory, pending=0):
        root = Path(directory).resolve()
        (root / 'seed43').mkdir()
        worker = {'pid': 123, 'start_ticks': 99, 'state': 'S',
                  'cmdline': f'python scripts/retrieval/run_genloc.py --config {root}/configs/seed43.json --output {root}/seed43 '}
        (root / 'STOP_AFTER_SEED43.json').write_text(json.dumps({
            'stop_after_seed': 43, 'skip_seeds': [44], 'active_worker': worker}))
        summary = {'status': 'running' if pending else 'completed_with_failures',
                   'selected_samples': 2294, 'attempted_samples': 2294 - pending,
                   'successful_samples': 2250 - pending, 'failed_samples': 44,
                   'pending_samples': pending, 'metrics': None if pending else {'MAP@10': .6}}
        (root / 'seed43/summary.json').write_text(json.dumps(summary))
        return root, worker

    def test_existing_worker_finishes_before_audit_and_seed44_is_never_launched(self):
        with tempfile.TemporaryDirectory() as directory:
            root, worker = self.fixture(directory)
            events = []
            process = MagicMock(pid=456)
            process.wait.return_value = 0
            def launch(*args, **kwargs):
                events.append('audit')
                return process
            with patch.object(finalizer, 'process_identity', side_effect=[worker, None]), \
                 patch.object(finalizer.time, 'sleep', side_effect=lambda _: events.append('wait_worker')), \
                 patch.object(finalizer.subprocess, 'Popen', side_effect=launch) as popen, \
                 patch.object(finalizer, 'verified_run') as verify, \
                 patch.object(finalizer, 'aggregate_repetitions', return_value={'seeds': [42, 43]}) as aggregate:
                finalizer.finish(root)
            self.assertEqual(events, ['wait_worker', 'audit'])
            self.assertEqual(popen.call_count, 1)
            self.assertEqual(len(popen.call_args.kwargs['pass_fds']), 2)
            command = popen.call_args.args[0]
            self.assertIn('scripts/analysis/audit_genloc.py', command)
            self.assertNotIn('scripts/retrieval/run_genloc.py', command)
            verify.assert_called_once_with(root / 'seed43', 2294)
            aggregate.assert_called_once_with(root, [42, 43])
            state = json.loads((root / 'controller_status.json').read_text())
            result = json.loads((root / 'summary.json').read_text())
            self.assertEqual(state['status'], 'completed')
            self.assertEqual(state['skipped_seeds'], [44])
            self.assertEqual(result['seeds'], [42, 43])
            self.assertEqual(result['original_planned_seeds'], [42, 43, 44])
            self.assertFalse((root / 'seed44').exists())

    def test_dead_incomplete_worker_is_not_declared_finished_or_restarted(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.fixture(directory, pending=10)
            with patch.object(finalizer, 'process_identity', return_value=None), \
                 patch.object(finalizer.subprocess, 'Popen') as popen:
                with self.assertRaisesRegex(ValueError, 'Incomplete'):
                    finalizer.finish(root)
            popen.assert_not_called()
            self.assertFalse((root / 'summary.json').exists())
            self.assertEqual(json.loads((root / 'controller_status.json').read_text())['status'], 'stopped')

    def test_pid_reuse_and_zombie_are_not_treated_as_the_active_worker(self):
        worker = {'pid': 123, 'start_ticks': 99, 'cmdline': 'worker', 'state': 'S'}
        self.assertTrue(finalizer.same_worker(worker, worker))
        self.assertFalse(finalizer.same_worker({**worker, 'start_ticks': 100}, worker))
        self.assertFalse(finalizer.same_worker({**worker, 'state': 'Z'}, worker))
        self.assertFalse(finalizer.same_worker(None, worker))

    def test_old_entrypoint_honors_persisted_stop_override(self):
        with tempfile.TemporaryDirectory() as directory:
            root, _ = self.fixture(directory)
            with patch.object(finalizer, 'finish') as finish, \
                 patch.object(controller.subprocess, 'Popen') as popen:
                controller.control(root, Path('missing-original-config.json'))
            finish.assert_called_once_with(root)
            popen.assert_not_called()


if __name__ == '__main__':
    unittest.main()
