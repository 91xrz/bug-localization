import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

PROJECT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('genloc_full_controller',
    PROJECT / 'scripts/experiments/control_genloc_full_swe.py')
controller = importlib.util.module_from_spec(spec)
spec.loader.exec_module(controller)


class FullControllerTests(unittest.TestCase):
    def run_fixture(self, root, seed, score, *, pending=0, audit_complete=True):
        folder = root / f'seed{seed}'
        folder.mkdir()
        summary = {'status': 'completed_with_failures' if not pending else 'running',
                   'selected_samples': 2294, 'attempted_samples': 2294 - pending,
                   'pending_samples': pending, 'successful_samples': 2000,
                   'failed_samples': 294 - pending,
                   'identity_sha256': f'run-{seed}', 'metrics': {'MAP@10': score},
                   'initial_retrieval_metrics': {'MAP@10': 0.3}}
        verified = {'status': 'passed', 'complete': audit_complete,
                    'samples': 2294 - pending, 'pending': pending,
                    'identity_sha256': f'run-{seed}', 'selection_sha256': 'same-selection',
                    'metrics': summary['metrics'], 'usage': {'calls': 10000}}
        for filename, data in [('summary.json', summary), ('verification.json', verified),
                               ('effective_config.json', {'genloc': {'seed': seed}}),
                               ('provenance.json', {'identity': {'config': {'seed': seed},
                                'generation': {'settings': {'seed': seed}},
                                'implementation': 'fixed'}})]:
            (folder / filename).write_text(json.dumps(data))
        return folder

    def test_averages_separate_failure_inclusive_metrics_with_sample_std(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed, score in zip((42, 43, 44), (0.4, 0.5, 0.6)):
                self.run_fixture(root, seed, score)
            result = controller.aggregate_repetitions(root, [42, 43, 44])
            self.assertTrue(result['is_final'])
            self.assertEqual(result['metrics']['MAP@10']['mean'], 0.5)
            self.assertAlmostEqual(result['metrics']['MAP@10']['std'], 0.1)
            self.assertEqual([r['failed'] for r in result['repetitions']], [294] * 3)

    def test_partial_run_and_partial_audit_cannot_be_final(self):
        for pending, complete in ((1, False), (0, False)):
            with self.subTest(pending=pending), tempfile.TemporaryDirectory() as directory:
                folder = self.run_fixture(Path(directory), 42, 0.5,
                                          pending=pending, audit_complete=complete)
                with self.assertRaises(ValueError):
                    controller.verified_run(folder, 2294)

    def test_mixed_selections_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (42, 43, 44):
                folder = self.run_fixture(root, seed, 0.5)
            path = folder / 'verification.json'
            data = json.loads(path.read_text())
            data['selection_sha256'] = 'different-selection'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'different selections'):
                controller.aggregate_repetitions(root, [42, 43, 44])

    def test_changed_implementation_between_seeds_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for seed in (42, 43, 44):
                folder = self.run_fixture(root, seed, 0.5)
            path = folder / 'provenance.json'
            data = json.loads(path.read_text())
            data['identity']['implementation'] = 'changed'
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, 'protocol identities'):
                controller.aggregate_repetitions(root, [42, 43, 44])


if __name__ == '__main__':
    unittest.main()
