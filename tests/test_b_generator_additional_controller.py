import copy
import importlib.util
import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('additional_controller_test', ROOT / 'scripts/experiments/control_b_generator_additional.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


class AdditionalControllerTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / 'full').mkdir()
        self.processes = {
            10: {'pid': 10, 'state': 'S', 'starttime': 101, 'cmdline': 'python scripts/experiments/pipeline_b_generator_downstream.py'},
            20: {'pid': 20, 'state': 'T', 'starttime': 202, 'cmdline': 'python scripts/experiments/control_b_generator_swap.py --phase full'},
        }
        controller.save(self.root / 'full/pipeline_status.json', {'pid': 10, 'controller': self.processes[20]})
        controller.save(self.root / 'full/status.json', {'pid': 20})
        self.signals = []
        def info(pid):
            return copy.deepcopy(self.processes.get(pid))
        def same(identity):
            current = info(identity['pid'])
            if current and current['starttime'] != identity['starttime']:
                raise RuntimeError('PID reused')
            return current
        def send(identity, number):
            same(identity)
            self.signals.append((identity['pid'], number))
            self.processes[identity['pid']]['state'] = 'T' if number == signal.SIGSTOP else 'S'
        for name, value in [('process_info', info), ('same_process', same), ('checked_signal', send)]:
            context = patch.object(controller, name, side_effect=value)
            context.start()
            self.addCleanup(context.stop)
        self.guard = controller.SchedulerGuard(self.root, self.root / 'identities.json')

    def test_only_resumes_scheduler_it_paused(self):
        self.guard.acquire()
        self.assertEqual(self.signals, [(10, signal.SIGSTOP)])
        self.assertEqual(set(self.guard.paused), {'pipeline'})
        self.guard.acquire()
        self.assertEqual(len(self.signals), 1)
        self.guard.release()
        self.assertEqual(self.signals, [(10, signal.SIGSTOP), (10, signal.SIGCONT)])
        self.assertEqual(self.processes[20]['state'], 'T')

    def test_both_active_schedulers_pause_in_dependency_order(self):
        self.processes[20]['state'] = 'S'
        self.guard.acquire()
        self.guard.release()
        self.assertEqual(self.signals, [(10, signal.SIGSTOP), (20, signal.SIGSTOP),
                                       (20, signal.SIGCONT), (10, signal.SIGCONT)])

    def test_unknown_command_and_reused_pid_never_receive_signal(self):
        self.guard.discover()
        self.processes[10]['starttime'] += 1
        with self.assertRaisesRegex(RuntimeError, 'PID/starttime changed'):
            self.guard.acquire()
        self.assertEqual(self.signals, [])
        self.processes[10]['starttime'] -= 1
        self.processes[10]['cmdline'] = 'unrelated process'
        with self.assertRaisesRegex(RuntimeError, 'unknown scheduler'):
            self.guard.acquire()
        self.assertEqual(self.signals, [])

    def test_exited_scheduler_is_not_signaled(self):
        self.guard.discover()
        self.processes[10]['state'] = 'Z'
        self.guard.acquire()
        self.guard.release()
        self.assertEqual(self.signals, [])

    def test_existing_stopped_schedulers_are_never_owned(self):
        self.processes[10]['state'] = 'T'
        self.guard.acquire()
        self.guard.release()
        self.assertEqual(self.signals, [])

    def test_spawned_worker_blocks_before_it_allocates_gpu_or_updates_status(self):
        self.processes[30] = {'pid': 30, 'state': 'R', 'starttime': 303,
            'cmdline': 'python scripts/experiments/run_b_generator_distilled.py --model mistral7b --seed 20261203'}
        self.guard.acquire()
        with patch.object(controller, 'child_pids', side_effect=lambda pid: [30] if pid == 10 else []):
            self.assertEqual([v['pid'] for v in self.guard.active_worker_blockers()], [30])
            self.processes[30]['state'] = 'Z'
            self.assertEqual(self.guard.active_worker_blockers(), [])
        self.guard.release()

    def test_established_retrieval_can_continue_with_new_generation(self):
        self.processes[30] = {'pid': 30, 'state': 'R', 'starttime': 303,
            'cmdline': 'python scripts/experiments/run_b_generator_retrieval.py --stage retrieve --model mistral7b'}
        with patch.object(controller, 'child_pids', side_effect=lambda pid: [30] if pid == 10 else []):
            self.assertEqual(len(self.guard.active_worker_blockers()), 1)
            (self.root / 'full/pipeline_retrieval_mistral7b.log').write_text('Encoded 1/1 new texts; cached=0\n')
            self.assertEqual(self.guard.active_worker_blockers(), [])

    def test_terminal_summary_cannot_confuse_smoke_with_full(self):
        value = {'status': 'completed', 'selected_samples': 3, 'positions': [1, 1163, 1374],
                 'attempted_samples': 3, 'successful_samples': 2, 'failed_samples': 1, 'pending_samples': 0}
        self.assertTrue(controller.complete(value, [1, 1163, 1374]))
        self.assertFalse(controller.complete(value, list(range(1, 2295))))
        self.assertFalse(controller.complete({**value, 'successful_samples': 3}, [1, 1163, 1374]))

    def test_smoke_gate_requires_identical_code_and_each_model_seed_success(self):
        valid = {'attempted_samples': 3, 'successful_samples': 1, 'failed_samples': 2, 'pending_samples': 0}
        value = {'status': 'completed', 'files_sha256': {'code': 'hash'},
                 'validated_arms': {arm: {str(seed): dict(valid) for seed in [20261203, 20261204]}
                                    for arm in ['gemma4_12b', 'qwen25_7b']}}
        controller.save(self.root / 'smoke/status.json', value)
        controller.smoke_gate(self.root, {'code': 'hash'}, ['gemma4_12b', 'qwen25_7b'], [20261203, 20261204])
        with self.assertRaisesRegex(ValueError, 'identical scientific'):
            controller.smoke_gate(self.root, {'code': 'changed'}, ['gemma4_12b'], [20261203])
        value['validated_arms']['qwen25_7b']['20261204']['successful_samples'] = 0
        controller.save(self.root / 'smoke/status.json', value)
        with self.assertRaisesRegex(ValueError, 'at least one success'):
            controller.smoke_gate(self.root, {'code': 'hash'}, ['gemma4_12b', 'qwen25_7b'], [20261203, 20261204])

    def test_download_wait_does_not_block_gemma_downstream(self):
        positions = [1, 1163, 1374]
        controller.save(self.root / 'smoke_selection.json', {'positions': positions})
        cfg = {'output': str(self.root), 'arms': {
            'gemma4_12b': {'physical_gpu': 0, 'generation_devices': [0, 1]},
            'qwen25_7b': {'physical_gpu': 1, 'generation_devices': [1]}},
            'cpu_threads': 4, 'generation_min_free_mib': 19000,
            'gemma_generation_min_free_mib': 20000, 'retrieval_min_free_mib': 2500}
        ext = {'seeds': [20261203, 20261204], 'minimum_free_mib': 12000}
        final = {'status': 'completed', 'positions': positions, 'selected_samples': 3,
                 'attempted_samples': 3, 'successful_samples': 3, 'failed_samples': 0, 'pending_samples': 0}
        for arm in cfg['arms']:
            controller.save(self.root / arm / 'generation_status.json', {
                'status': 'completed', 'requested_positions': positions, 'selected_samples': 3,
                'processed': 3, 'successful': 3, 'failed': 0, 'pending': 0})
            for stage in ['retrieve', 'seed20261203', 'seed20261204']:
                controller.save(controller.summary_path(self.root, arm, stage), final)
        commands = []
        def spawn(argv, **kwargs):
            commands.append(argv)
            return SimpleNamespace(pid=30, returncode=0, poll=lambda: 0)
        def gemma_finished():
            return any('--seed' in cmd and cmd[cmd.index('--seed') + 1] == '20261204'
                       and cmd[cmd.index('--model') + 1] == 'gemma4_12b' for cmd in commands)
        guard = SimpleNamespace(paused={}, acquire=lambda: None, release=lambda: None, active_worker_blockers=lambda: [])
        with patch.object(controller.subprocess, 'Popen', side_effect=spawn), \
             patch.object(controller, 'process_info', return_value={'pid': 30, 'starttime': 303}), \
             patch.object(controller, 'free_memory', return_value={0: 24000, 1: 24000}), \
             patch.object(controller, 'download_ready', side_effect=lambda root: gemma_finished()), \
             patch.object(controller, 'evaluation_complete', return_value={'passed': True}), \
             patch.object(controller.time, 'sleep'):
            controller.run_phase('smoke', self.root / 'config.json', cfg, ext, {}, guard, .1)
        sequence = [(cmd[cmd.index('--model') + 1], cmd) for cmd in commands if '--model' in cmd]
        first_qwen = next(index for index, (arm, _) in enumerate(sequence) if arm == 'qwen25_7b')
        self.assertEqual(first_qwen, 4)
        self.assertEqual(controller.read(self.root / 'smoke/status.json')['status'], 'completed')

    def test_download_completion_requires_passed_verification(self):
        self.assertFalse(controller.download_ready(self.root))
        controller.save(self.root / 'downloads/qwen25_7b_status.json', {'status': 'completed'})
        self.assertFalse(controller.download_ready(self.root))
        controller.save(self.root / 'downloads/qwen25_7b_verification.json', {'status': 'passed'})
        self.assertTrue(controller.download_ready(self.root))
        controller.save(self.root / 'downloads/qwen25_7b_status.json', {'status': 'failed'})
        with self.assertRaisesRegex(RuntimeError, 'download stopped'):
            controller.download_ready(self.root)


if __name__ == '__main__':
    unittest.main()
