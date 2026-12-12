import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('b_generator_control', ROOT / 'scripts/experiments/control_b_generator_swap.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


class SmokeGateTests(unittest.TestCase):
    def test_same_implementation_and_complete_valid_result_are_required(self):
        hashes = {'runner': 'a'}
        smoke = {'status': 'completed', 'files_sha256': hashes,
                 'validated_arms': {'mistral7b': {'20261203': {'attempted_samples': 3,
                     'pending_samples': 0, 'successful_samples': 2, 'failed_samples': 1},
                     '20261204': {'attempted_samples': 3, 'pending_samples': 0,
                     'successful_samples': 2, 'failed_samples': 1}}}}
        seeds = [20261203, 20261204]
        controller.require_smoke(smoke, hashes, ['mistral7b'], seeds)
        with self.assertRaisesRegex(ValueError, 'Implementation'):
            controller.require_smoke(smoke, {'runner': 'b'}, ['mistral7b'], seeds)
        with self.assertRaisesRegex(ValueError, 'three fixed'):
            controller.require_smoke(smoke, hashes, ['mistral7b', 'qwen25coder7b'], seeds)
        smoke['validated_arms']['mistral7b']['20261203'].update(successful_samples=0, failed_samples=3)
        with self.assertRaisesRegex(ValueError, 'end-to-end'):
            controller.require_smoke(smoke, hashes, ['mistral7b'], seeds)


if __name__ == '__main__':
    unittest.main()
