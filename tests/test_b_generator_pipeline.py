import importlib.util
import json
from pathlib import Path
import signal
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

PATH = Path(__file__).resolve().parents[1] / 'scripts/experiments/pipeline_b_generator_downstream.py'
spec = importlib.util.spec_from_file_location('b_generator_pipeline_tested', PATH)
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)


def terminal(generation=False):
    value = {'status': 'completed', 'selected_samples': 2, 'positions': [1, 2]}
    value.update({'processed': 2, 'successful': 1, 'failed': 1, 'pending': 0} if generation else
                 {'attempted_samples': 2, 'successful_samples': 1, 'failed_samples': 1, 'pending_samples': 0})
    return value


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)

    def test_terminal_requires_full_scope_and_counts(self):
        assert pipeline.complete(terminal(), 2)
        assert pipeline.complete(terminal(True), 2, True)
        for changed in ({'positions': [1, 3]}, {'selected_samples': 3}, {'pending_samples': 1}, {'successful_samples': 2}, {'status': 'running'}):
            assert not pipeline.complete({**terminal(), **changed}, 2)


    def test_stat_and_pid_reuse(self):
        raw = '123 (name with ) spaces) ' + ' '.join(['S', '12', '123'] + ['0'] * 16 + ['9876'])
        assert pipeline.parse_stat(raw) == {'state': 'S', 'ppid': 12, 'pgrp': 123, 'starttime': 9876}
        with patch.object(pipeline, 'process_info', return_value={'starttime': 2}):
            with self.assertRaisesRegex(RuntimeError, 'PID reused'):
                pipeline.alive({'pid': 123, 'starttime': 1})


    def test_initialization_marker_uses_current_attempt(self):
        tmp_path = Path(self.directory.name)
        log = tmp_path / 'log'
        first = b'Encoded 1/1 new texts\n'
        log.write_bytes(first + b'new attempt\n')
        worker = {'log': str(log), 'log_offset': len(first)}
        assert not pipeline.initialization_done(worker)
        log.write_bytes(log.read_bytes() + first)
        assert pipeline.initialization_done(worker)


    def test_validation_failure_stops_adopted_then_resumes_controller(self):
        tmp_path = Path(self.directory.name)
        root = tmp_path / 'output'
        (root / 'full').mkdir(parents=True)
        (root / 'full/status.json').write_text(json.dumps({'pid': 10, 'stage': 'generation', 'original': 'retained'}))
        (root / 'queue_status.json').write_text(json.dumps({'pid': 20, 'original': 'retained'}))
        cfg = tmp_path / 'cfg.json'
        cfg.write_text(json.dumps({'output': str(root), 'expected_samples': 2, 'arms': {'arm': {'physical_gpu': 0}}}))
        distilled = tmp_path / 'distilled.json'
        distilled.write_text('{}')
        identities = {10: {'pid': 10, 'ppid': 20, 'state': 'T', 'starttime': 1},
                      20: {'pid': 20, 'state': 'S', 'starttime': 2},
                      30: {'pid': 30, 'state': 'S', 'starttime': 3, 'cmdline': f'run_b_generator_retrieval.py --stage retrieve --model arm --config {cfg} --output {root}'}}
        events = []
        args = SimpleNamespace(config=cfg, handoff=None, controller_pid=10, queue_pid=20,
                               generation_pid=[], adopt_retrieval=['arm=30'], poll_seconds=.01)
        with patch.object(pipeline, 'DISTILLED_CONFIG', distilled), \
             patch.object(pipeline, 'capture', side_effect=lambda pid, expected: identities[pid]), \
             patch.object(pipeline, 'same_process', side_effect=lambda identity: identity), \
             patch.object(pipeline, 'verify_frozen', side_effect=ValueError('frozen changed')), \
             patch.object(pipeline, 'stop_worker', side_effect=lambda worker: events.append(('stop', worker['identity']['pid']))), \
             patch.object(pipeline, 'checked_signal', side_effect=lambda identity, number: events.append(('signal', identity['pid'], number))):
            with self.assertRaisesRegex(ValueError, 'frozen changed'):
                pipeline.run(args)
        assert events == [('stop', 30), ('signal', 10, signal.SIGCONT)]
        assert json.loads((root / 'full/status.json').read_text())['original'] == 'retained'
        assert json.loads((root / 'queue_status.json').read_text())['pid'] == 20
        assert json.loads((root / 'full/pipeline_status.json').read_text())['status'] == 'stopped'

if __name__ == '__main__':
    unittest.main()
