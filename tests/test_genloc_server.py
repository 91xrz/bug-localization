import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


PROJECT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('prepare_genloc_server',
    PROJECT / 'scripts/datasets/prepare_genloc_server.py')
server = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(server)


class GenLocServerTests(unittest.TestCase):
    def fixture(self, root):
        manifest = root / 'models/BLAgent-Qwen3-8B-BF16/manifest.json'
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({'gguf_path': str(root / 'model.gguf'),
                                       'gguf_sha256': 'fixed', 'server_sha256': 'fixed'}))
        config = root / 'models/Qwen3-8B/config.json'
        config.parent.mkdir(parents=True)
        config.write_text(json.dumps({'num_hidden_layers': 36}))

    def test_default_manifest_remains_reusable(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with patch.object(server, 'PROJECT', root), patch.object(server, 'sha256_file', return_value='fixed'):
                record = server.prepare()
                self.assertEqual(record, server.prepare())
                self.assertNotIn('split_mode', record)
                self.assertNotIn('--fit', record['command'])
                self.assertTrue(record['flash_attention'])
                with self.assertRaisesRegex(ValueError, 'manifest differs'):
                    server.prepare(flash_attention='off')

    def test_two_gpu_manifest_preserves_bf16_and_single_slot(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root)
            with patch.object(server, 'PROJECT', root), patch.object(server, 'sha256_file', return_value='fixed'):
                record = server.prepare(visible_gpus='0,1', split_mode='layer', tensor_split='1,1',
                    main_gpu=0, flash_attention='off', fit='off', batch_size=512, verify_gpu=True)
            command = record['command']
            for flag, value in [('--split-mode', 'layer'), ('--tensor-split', '1,1'),
                                ('--main-gpu', '0'), ('--fit', 'off'), ('-b', '512'),
                                ('-np', '1'), ('-ngl', '99'), ('-fa', 'off'),
                                ('--cache-type-k', 'f16'), ('--cache-type-v', 'f16')]:
                self.assertEqual(command[command.index(flag) + 1], value)
            self.assertEqual(record['gguf_sha256'], 'fixed')
            self.assertEqual(record['slots'], 1)
            self.assertEqual(record['per_slot_context'], 32768)
            self.assertEqual(record['model_layers'], 37)
            self.assertEqual(record['cuda_visible_devices'], '0,1')
            self.assertFalse(record['flash_attention'])

    def test_invalid_gpu_splits_are_rejected_before_model_access(self):
        for overrides in [dict(visible_gpus='0,0'), dict(split_mode='row'),
                          dict(visible_gpus='0,1', split_mode='layer', tensor_split='1'),
                          dict(visible_gpus='0,1', split_mode='layer', tensor_split='1,nan'),
                          dict(visible_gpus='0,1', split_mode='layer', tensor_split='1,0'),
                          dict(main_gpu=1), dict(verify_gpu=True)]:
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                server.prepare(**overrides)

    def test_gpu_evidence_rejects_cpu_fallback_or_missing_gpu_kv(self):
        log = ('offloaded 37/37 layers to GPU\nflash_attn = disabled\n'
               'CUDA0 KV buffer size = 2304 MiB\nCUDA1 KV buffer size = 2304 MiB\n'
               'K (f16): 2304 MiB, V (f16): 2304 MiB\ngraph splits = 3\n')
        evidence = server.gpu_log_evidence(log, 37, 2, 'off')
        self.assertEqual(evidence['graph_splits'], 3)
        self.assertEqual(evidence['total_layers'], 37)
        for invalid in [log.replace('37/37', '36/37'), log.replace('splits = 3', 'splits = 74'),
                        log.replace('CUDA1 KV', 'CPU KV'), log.replace('disabled', 'enabled'),
                        log.replace('V (f16)', 'V (q8_0)')]:
            with self.subTest(log=invalid), self.assertRaises(RuntimeError):
                server.gpu_log_evidence(invalid, 37, 2, 'off')


if __name__ == '__main__':
    unittest.main()
