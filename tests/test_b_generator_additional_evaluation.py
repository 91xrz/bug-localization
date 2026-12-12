import copy
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import evaluate_b_generator_additional as e


class AdditionalEvaluationTests(unittest.TestCase):
    def test_new_configuration_validated_without_old_arm_substitution(self):
        path = ROOT / 'configs/experiments/b_generator_swap_additional_20261205.json'
        before = path.read_bytes()
        config = e.read(path)
        e.validate_source_config(config)
        self.assertEqual(set(config['arms']), {'gemma4_12b', 'qwen25_7b'})
        bad = copy.deepcopy(config)
        bad['arms'] = {'mistral7b': {}, 'qwen25coder7b': {}}
        with self.assertRaisesRegex(ValueError, 'additional generator arms'):
            e.validate_source_config(bad)
        self.assertEqual(path.read_bytes(), before)

    def test_old_output_is_never_accepted(self):
        config = e.read(ROOT / 'configs/experiments/b_generator_swap_additional_20261205.json')
        config['output'] = e.OLD_OUTPUT
        with self.assertRaisesRegex(ValueError, 'isolated'):
            e.validate_source_config(config)

    def test_additional_implementation_hashes_required_and_verified(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            path = project / 'wrapper.py'
            path.write_text('first')
            inventory = {'wrapper.py': e.sha(path)}
            e.verify_inventory(inventory, {'wrapper.py'}, project)
            with self.assertRaisesRegex(ValueError, 'missing'):
                e.verify_inventory(inventory, {'another.py'}, project)
            path.write_text('changed')
            with self.assertRaisesRegex(ValueError, 'implementation changed'):
                e.verify_inventory(inventory, {'wrapper.py'}, project)

    def test_native_loading_class_precision_devices_and_completeness(self):
        planned = {'model_class': 'Gemma4UnifiedForConditionalGeneration',
                   'device_map': {'embed': 0, 'layer': 1}, 'generation_devices': [0, 1]}
        value = {'model_loading': {'model_class': planned['model_class'], 'dtype': 'torch.bfloat16',
                 'device_map': planned['device_map'], 'gpu_names': ['a', 'b'], 'loading_info': {'missing_keys': ['lm_head.weight']}}}
        identity = {'model_loading': planned}
        e.verify_actual_loading(value, identity)
        for key, changed in [('dtype', 'torch.float16'), ('model_class', 'OtherClass'),
                             ('device_map', {'embed': 0, 'layer': 'cpu'})]:
            modified = copy.deepcopy(value)
            modified['model_loading'][key] = changed
            with self.assertRaisesRegex(ValueError, 'Actual native loading'):
                e.verify_actual_loading(modified, identity)
        value['model_loading']['loading_info']['missing_keys'] = ['layer.weight']
        with self.assertRaisesRegex(ValueError, 'Incomplete'):
            e.verify_actual_loading(value, identity)

    def test_overlength_failure_does_not_require_model_loading(self):
        e.verify_actual_loading({'error_type': 'InputTooLong', 'status': 'failed', 'output_token_ids': []}, {})
        with self.assertRaisesRegex(ValueError, 'executed generation'):
            e.verify_actual_loading({'error_type': 'InputTooLong', 'status': 'failed', 'output_token_ids': [1]}, {})

    def test_cross_round_reference_signature_uses_identical_predictions(self):
        with tempfile.TemporaryDirectory() as directory:
            root, old = Path(directory) / 'new', Path(directory) / 'old'
            sample = {'position': 1, 'dataset_row': 0, 'repository': 'p/r', 'issue_id': 1, 'before_fix_sha': 'c'}
            raw = {**sample, 'status': 'ok', 'gold': ['a'], 'rankings': {'B': ['a'], 'AB': ['b']}}
            distilled = {**sample, 'variants': {'full_distilled': {'20261203': {'orders': {'Max': ['a'], 'C': ['a']},
                                                                           'metrics': {'C': {'Top1': 1}}}}}}
            for folder in (root, old):
                e.save(folder / 'reference/cases/0001.json', raw)
                e.save(folder / 'reference_distilled/cases/0001.json', distilled)
            ctx = {'output': root, 'selection': {'samples': [sample], 'selection_sha256': 'same'},
                   'source_config': {'reference_model': 'Qwen3'}, 'config': {'manifest_sha256': 'frozen'}}
            result = e.reference_signature(ctx, [1], old)
            self.assertEqual(result['previous_round_verified_overlap'], 1)
            self.assertEqual(result['positions'], [1])
            changed = copy.deepcopy(raw)
            changed['rankings']['B'] = ['other']
            e.save(old / 'reference/cases/0001.json', changed)
            with self.assertRaisesRegex(ValueError, 'Cross-round'):
                e.reference_signature(ctx, [1], old)


if __name__ == '__main__':
    unittest.main()
