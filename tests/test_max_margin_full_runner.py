import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from run_max_margin_full import source_models, validate_source_pair


class FullEvaluationRunnerTests(unittest.TestCase):
    def test_uses_each_locked_checkpoint_and_original_split_labels(self):
        selection = {'best_student': {'epoch': 3}, 'models': [
            {'seed': 1, 'trial': 'seed1_lr5e-05', 'adapter_path': '/fixed/seed1/epoch3', 'adapter_sha256': 'one'},
            {'seed': 2, 'trial': 'seed2_lr5e-05', 'adapter_path': '/fixed/seed2/epoch3', 'adapter_sha256': 'two'}]}
        result = source_models(selection)
        self.assertEqual(result['seed1']['labels']['validation'], 'seed1_lr5e-05_epoch3')
        self.assertEqual(result['seed2']['labels']['test'], 'test_seed2')
        self.assertEqual(result['seed1']['adapter_path'], '/fixed/seed1/epoch3')
        self.assertIsNone(result['base']['adapter_path'])
        changed = copy.deepcopy(selection)
        changed['models'].append(changed['models'][0])
        with self.assertRaises(ValueError):
            source_models(changed)

    def test_cached_splits_must_use_identical_model_scoring_and_complete_rows(self):
        manifest = {'student_sha256': 'model', 'config_sha256': 'config',
                    'evaluator_sha256': 'evaluator', 'scorer_sha256': 'scorer',
                    'formula': '.75z+.25u+4p', 'head': 10,
                    'chunk_max_tokens': 1536, 'joint_max_tokens': 4096}
        manifests = {'validation': manifest, 'test': copy.deepcopy(manifest)}
        counts = {'validation': 400, 'test': 1294}
        self.assertEqual(validate_source_pair(manifests, counts), 'model')
        for field, value in [('student_sha256', 'another-model'), ('config_sha256', 'different-batch'),
                             ('formula', 'other-fusion'), ('chunk_max_tokens', 512)]:
            changed = copy.deepcopy(manifests)
            changed['test'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_source_pair(changed, counts)
        with self.assertRaises(ValueError):
            validate_source_pair(manifests, {'validation': 399, 'test': 1294})


if __name__ == '__main__':
    unittest.main()
