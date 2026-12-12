import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / '.runtime/b_generator_additional/accelerate-1.12.0'), str(ROOT / 'src')]
from bug_localization import b_generator_additional as additional
from bug_localization import b_generator_swap as original


class TokenList(list):
    def tolist(self):
        return list(self)


class AdditionalGeneratorTests(unittest.TestCase):
    def config(self):
        return {'arms': {'gemma4_12b': {'generation_devices': [0, 1],
                'generation_device_map': 'fixed_24_layers_per_gpu'},
                'qwen25_7b': {'generation_devices': [1]}}}

    def test_fixed_gemma_partition_preserves_native_tie_and_covers_all_parameters(self):
        import torch
        from transformers import AutoConfig, Gemma4UnifiedForConditionalGeneration
        config = AutoConfig.from_pretrained(ROOT / 'models/Gemma-4-12B-it', local_files_only=True)
        placement = additional.model_loading(self.config(), 'gemma4_12b', config)
        with torch.device('meta'):
            model = Gemma4UnifiedForConditionalGeneration(config)
        device_map = placement['device_map']
        ownership = {}
        for name, parameter in model.named_parameters():
            owners = [device for prefix, device in device_map.items() if name == prefix or name.startswith(prefix + '.')]
            self.assertEqual(len(owners), 1, name)
            ownership[owners[0]] = ownership.get(owners[0], 0) + parameter.numel() * 2
        self.assertEqual(device_map['model.language_model.embed_tokens'], device_map['lm_head'])
        self.assertEqual([device_map[f'model.language_model.layers.{i}'] for i in range(48)], [0] * 24 + [1] * 24)
        self.assertTrue(model.lm_head.weight is model.model.language_model.embed_tokens.weight)
        self.assertLess(ownership[0], 14 * 2**30)
        self.assertLess(ownership[1], 12 * 2**30)
        self.assertFalse(torch.cuda.is_initialized())

    def test_qwen_preserves_untied_head_and_uses_one_logical_gpu(self):
        from transformers import AutoConfig
        config = AutoConfig.from_pretrained(ROOT / 'models/Qwen2.5-7B-Instruct', local_files_only=True)
        placement = additional.model_loading(self.config(), 'qwen25_7b', config)
        self.assertEqual(placement['device_map'], {'': 0})
        self.assertEqual(placement['generation_devices'], [1])
        self.assertFalse(placement['tie_word_embeddings'])

    def test_native_gemma_prompt_preserves_system_payload_and_disables_thinking(self):
        from transformers import AutoTokenizer
        generator = additional.AdditionalNativeGenerator.__new__(additional.AdditionalNativeGenerator)
        generator.tokenizer = AutoTokenizer.from_pretrained(ROOT / 'models/Gemma-4-12B-it', local_files_only=True)
        payload = {'original_report': '解析空字符串时 ValueError'}
        ids = generator.tokenize(payload)['input_ids'][0].tolist()
        decoded = generator.tokenizer.decode(ids)
        self.assertEqual(ids[0], generator.tokenizer.bos_token_id)
        self.assertNotEqual(ids[1], generator.tokenizer.bos_token_id)
        self.assertIn(original.PROMPT_DIRECT.strip(), decoded)
        self.assertIn(json.dumps(payload, ensure_ascii=False), decoded)
        self.assertNotIn(generator.tokenizer.convert_tokens_to_ids('<|think|>'), ids)
        self.assertTrue(decoded.endswith('<|turn>model\n<|channel>thought\n<channel|>'))
        native = json.loads((ROOT / 'models/Gemma-4-12B-it/generation_config.json').read_text())
        self.assertEqual(native['eos_token_id'], [1, 106, 50])

    def test_bad_checkpoint_precision_or_device_placement_is_rejected(self):
        weight = object()
        parameter = SimpleNamespace(device=SimpleNamespace(type='cuda', index=0), dtype='torch.bfloat16',
                                    is_floating_point=lambda: True)
        model = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=weight),
            get_output_embeddings=lambda: SimpleNamespace(weight=weight), hf_device_map={'': 0},
            named_parameters=lambda: [('weight', parameter)])
        expected = {'device_map': {'': 0}, 'generation_devices': [1], 'tie_word_embeddings': True}
        additional.validate_loaded_model(model, {'missing_keys': ['lm_head.weight']}, expected)
        with self.assertRaisesRegex(ValueError, 'load cleanly'):
            additional.validate_loaded_model(model, {'missing_keys': ['other.weight']}, expected)
        parameter.dtype = 'torch.float16'
        with self.assertRaisesRegex(ValueError, 'precision'):
            additional.validate_loaded_model(model, {}, expected)
        parameter.dtype = 'torch.bfloat16'
        parameter.device.type = 'cpu'
        with self.assertRaisesRegex(ValueError, 'CPU/disk/meta'):
            additional.validate_loaded_model(model, {}, expected)

    def test_single_gpu_without_dispatch_metadata_uses_verified_parameter_placement(self):
        parameters = [SimpleNamespace(device=SimpleNamespace(type='cuda', index=0),
                        dtype='torch.bfloat16', is_floating_point=lambda: True) for _ in range(2)]
        model = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=parameters[0]),
            get_output_embeddings=lambda: SimpleNamespace(weight=parameters[1]),
            named_parameters=lambda: [('embed.weight', parameters[0]), ('lm_head.weight', parameters[1])])
        expected = {'device_map': {'': 0}, 'generation_devices': [1], 'tie_word_embeddings': False}
        self.assertEqual(additional.validate_loaded_model(model, {}, expected), {'': 0})
        self.assertFalse(hasattr(model, 'hf_device_map'))
        for device_type, index in [('cpu', None), ('meta', None), ('cuda', 1)]:
            with self.subTest(device_type=device_type, index=index):
                parameters[1].device = SimpleNamespace(type=device_type, index=index)
                with self.assertRaisesRegex(ValueError, 'CPU/disk/meta'):
                    additional.validate_loaded_model(model, {}, expected)
        parameters[1].device = SimpleNamespace(type='cuda', index=0)
        parameters[1].dtype = 'torch.float16'
        with self.assertRaisesRegex(ValueError, 'precision'):
            additional.validate_loaded_model(model, {}, expected)

    def test_missing_dispatch_metadata_cannot_validate_multi_gpu_or_empty_model(self):
        model = SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=None),
            get_output_embeddings=lambda: SimpleNamespace(weight=None), named_parameters=lambda: [])
        expected = {'device_map': {'': 0}, 'generation_devices': [1], 'tie_word_embeddings': True}
        with self.assertRaisesRegex(ValueError, 'without model parameters'):
            additional.validate_loaded_model(model, {}, expected)
        expected.update(device_map={'embed': 0, 'layers': 1}, generation_devices=[0, 1])
        with self.assertRaisesRegex(ValueError, 'Explicit device map'):
            additional.validate_loaded_model(model, {}, expected)

    def test_shared_record_contract_and_runtime_failures_remain_pending(self):
        sample = dict(position=1, dataset_row=0, repository='owner/repo', issue_id=1,
                      before_fix_sha='a' * 40, query_sha256='q', labels_sha256='l')
        fake = SimpleNamespace(settings=copy.deepcopy(original.SETTINGS),
            identity={'protocol': additional.PROTOCOL, 'generation_settings': original.SETTINGS,
                      'model_loading': {'dtype': 'bfloat16', 'generation_devices': [0, 1]}},
            tokenize=lambda payload: {'input_ids': [TokenList([1, 2])]},
            complete=Mock(return_value={'raw': json.dumps(dict(conflict='c', context='context',
                          functionality='function', logic='logic')), 'finished': True, 'output_tokens': 2}))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            record = additional.generate_one(fake, folder, sample, 'report')
            self.assertEqual(record['query'], 'context\nfunction\nlogic')
            original.validate_record(folder / 'generation/0001.json', sample, 'report', fake.identity)
        for error in (RuntimeError('CUDA out of memory'), ValueError('Checkpoint incomplete')):
            with self.subTest(error=str(error)), tempfile.TemporaryDirectory() as tmp:
                fake.complete.side_effect = error
                with self.assertRaises(type(error)):
                    additional.generate_one(fake, Path(tmp), sample, 'report')
                self.assertFalse((Path(tmp) / 'generation/0001.sha256').exists())
                self.assertEqual(original.read(Path(tmp) / 'attempts/0001/0001/infrastructure_error.json')['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
