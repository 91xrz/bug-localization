import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT / 'scripts/experiments/run_b_generator_additional_downstream.py'
spec = importlib.util.spec_from_file_location('additional_downstream_tests', PATH)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class AdditionalDownstreamTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / 'additional'
        self.source = self.root / 'source.json'
        self.distilled = self.root / 'distilled.json'
        self.arms = {arm: {'physical_gpu': i} for i, arm in enumerate(runner.ARMS)}
        self.source.write_text(json.dumps({'output': 'additional', 'arms': self.arms}))
        self.distilled.write_text(json.dumps({'output': 'additional', 'arms': self.arms,
            'source_config': 'source.json', 'seeds': [20261203, 20261204]}))
        for name, value in [('ROOT', self.root), ('OUTPUT', self.output)]:
            context = patch.object(runner, name, value)
            context.start()
            self.addCleanup(context.stop)

    def args(self, stage='retrieve', **kwargs):
        values = {'stage': stage, 'config': self.source if stage == 'retrieve' else self.distilled,
                  'output': None, 'model': 'gemma4_12b', 'seed': None if stage == 'retrieve' else 20261203,
                  'positions': '1,1163,1374', 'preflight': True}
        return SimpleNamespace(**{**values, **kwargs})

    def test_reject_wrong_round_output_and_stage_seed_before_backend(self):
        for args in (self.args(output=self.root / 'old_round'), self.args(seed=20261203),
                     self.args(stage='distilled', seed=1), self.args(positions='1,1')):
            with self.subTest(args=args), self.assertRaises(ValueError):
                runner.validate_options(args)

    def test_assigned_gpu_and_distilled_source_mapping_are_checked(self):
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '1'}):
            with self.assertRaisesRegex(ValueError, 'configured physical GPU'):
                runner.validate_options(self.args(preflight=False))
        cfg = json.loads(self.distilled.read_text())
        cfg['arms']['gemma4_12b']['physical_gpu'] = 1
        self.distilled.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(ValueError, 'source arm'):
            runner.validate_options(self.args(stage='distilled'))

    def test_resume_rejects_wrapper_or_config_identity_change(self):
        wrapper = self.root / 'wrapper.py'
        backend = self.root / 'backend.py'
        wrapper.write_text('wrapper')
        backend.write_text('backend')
        with patch.object(runner, '__file__', str(wrapper)), patch.object(runner, 'BACKENDS', {'retrieve': backend}):
            values = (self.output, 'gemma4_12b', 'retrieve', self.source, self.source)
            first = runner.bind_entrypoint(*values)
            self.assertEqual(first, runner.bind_entrypoint(*values))
            backend.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'resume identity changed'):
                runner.bind_entrypoint(*values)

    def test_distilled_dispatch_preserves_seed_positions_and_preflight(self):
        backend = SimpleNamespace(run=lambda *args: args)
        with patch.object(runner, 'bind_entrypoint'), patch.object(runner, 'load_backend', return_value=backend) as load:
            result = runner.run(self.args(stage='distilled', seed=20261204))
        load.assert_called_once_with('distilled')
        self.assertEqual(result, (self.distilled, self.output, 'gemma4_12b', 20261204, '1,1163,1374', True))

    def test_backend_failure_stays_pending_and_propagates(self):
        def fail(*args):
            raise ValueError('corrupt checksum')
        with patch.object(runner, 'bind_entrypoint'), patch.object(runner, 'load_backend', return_value=SimpleNamespace(run=fail)):
            with self.assertRaisesRegex(ValueError, 'corrupt checksum'):
                runner.run(self.args(stage='distilled'))
        value = json.loads((self.output / 'gemma4_12b/additional_entrypoint/distilled_interruption.json').read_text())
        self.assertEqual(value['error_type'], 'ValueError')
        self.assertTrue(value['state'].startswith('pending'))
        self.assertFalse((self.output / 'gemma4_12b/distilled').exists())

    def test_real_distilled_backend_import_has_no_live_package(self):
        code = """import importlib.util,sys
from pathlib import Path
p=Path(sys.argv[1]);s=importlib.util.spec_from_file_location('additional_isolation',p)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
b=m.load_backend('distilled')
assert callable(b.run)
assert not any(n=='bug_localization' or n.startswith('bug_localization.') for n in sys.modules)
"""
        subprocess.run([sys.executable, '-c', code, str(PATH)], check=True, cwd=ROOT)


if __name__ == '__main__':
    unittest.main()
