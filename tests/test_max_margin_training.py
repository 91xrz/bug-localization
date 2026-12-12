import copy
import json
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization import max_margin_training as m
from control_max_margin_distillation import choose_setting
from train_max_margin_distillation import save_adapter_atomic, atomic_checkpoint, read, save, trial_name
import control_max_margin_distillation as controller
from train_c_lora import install


class MaxMarginTrainingTests(unittest.TestCase):
    def test_replayed_gradient_matches_full_graph_with_ties_and_shared_files(self):
        parameters = torch.nn.Parameter(torch.tensor([1., 1., -2., 4., 3., 2., .5]))
        group = {'ids': [[i] * (i + 1) for i in range(7)],
                 'file_chunks': [[0, 1], [2, 3, 4], [5, 6]],
                 'pairs': [(0, 1, 3.), (2, 1, -1.), (0, 2, 0.)]}
        direct = m.margin_mse(m.file_maxima(parameters, group['file_chunks']), group['pairs'])
        expected, = torch.autograd.grad(direct / 3, parameters)
        def logits(rr, ids):
            return parameters[[row[0] for row in ids]]
        with patch.object(m, 'score_logits', logits):
            result = m.replay_update(None, group, budget=15, divisor=3)
        self.assertAlmostEqual(result, direct.item())
        torch.testing.assert_close(parameters.grad, expected, rtol=0, atol=0)
        self.assertEqual(parameters.grad[1].item(), 0.)
        self.assertEqual(parameters.grad[2].item(), 0.)

    def test_winner_is_recomputed_after_parameter_change(self):
        parameters = torch.nn.Parameter(torch.tensor([1., 2., 0., -.5]))
        group = {'ids': [[i] for i in range(4)], 'file_chunks': [[0, 1], [2, 3]],
                 'pairs': [(0, 1, 5.)]}
        def logits(rr, ids):
            return parameters[[row[0] for row in ids]]
        with patch.object(m, 'score_logits', logits):
            m.replay_update(None, group, 8)
            self.assertNotEqual(parameters.grad[1].item(), 0.)
            with torch.no_grad():
                parameters[0] = 3.
            parameters.grad = None
            m.replay_update(None, group, 8)
            self.assertNotEqual(parameters.grad[0].item(), 0.)
            self.assertEqual(parameters.grad[1].item(), 0.)

    def test_each_report_is_mean_weighted_not_pair_count_weighted(self):
        s = torch.tensor([1., 2., 3.], requires_grad=True)
        pairs = [(0, 1, 4.), (1, 2, -2.)]
        a = m.margin_mse(s, pairs)
        b = m.margin_mse(s, pairs * 5)
        self.assertEqual(a.item(), b.item())
        ga, = torch.autograd.grad(a, s)
        gb, = torch.autograd.grad(b, s)
        torch.testing.assert_close(ga, gb)

    def test_encoder_keeps_full_complete_prompt_and_all_chunks_of_paired_files(self):
        class Tokenizer:
            def __call__(self, texts, **kwargs):
                self.texts, self.kwargs = texts, kwargs
                return {'input_ids': [list(range(len(t))) for t in texts]}
        tokenizer = Tokenizer()
        rr = SimpleNamespace(tokenizer=tokenizer, config={'instruction': 'find bug'}, prefix=[91], suffix=[92])
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'input.json'
            inp = {'query': 'q' * 600, 'documents': [
                {'file_path': 'a', 'embedding_text': 'x' * 600},
                {'file_path': 'a', 'embedding_text': 'second'},
                {'file_path': 'b', 'embedding_text': 'b'},
                {'file_path': 'c', 'embedding_text': 'unused'}]}
            path.write_text(json.dumps(inp))
            row = {'id': 'one', 'status': 'ok', 'input_file': str(path),
                   'input_sha256': hashlib.sha256(path.read_bytes()).hexdigest(), 'paths': ['a', 'b', 'c'],
                   'teacher_scores': {'a': 4., 'b': 1., 'c': 0.},
                   'pairs': [{'left': 'a', 'right': 'b', 'target': 3.}]}
            group = m.encode_group(rr, row)
            self.assertEqual(len(group['ids']), 3)
            self.assertIn('x' * 600, tokenizer.texts[0])
            self.assertIn('q' * 600, tokenizer.texts[0])
            self.assertFalse(tokenizer.kwargs['truncation'])
            self.assertEqual(group['file_chunks'], [[0, 1], [2]])
            with self.assertRaises(ValueError):
                m.encode_group(rr, row, limit=100)

    def test_selection_uses_joint_seed_mean_and_keeps_baseline_on_exact_tie(self):
        base = {'epoch': 0, 'learning_rate': 0., 'mean_C_Top1': .7, 'mean_C_MAP@10': .6}
        equal = {**base, 'epoch': 3, 'learning_rate': 5e-5}
        worse = {**equal, 'mean_C_Top1': .69, 'mean_C_MAP@10': .8}
        self.assertEqual(choose_setting([equal, worse, base]), base)
        improved = {**equal, 'mean_C_Top1': .71}
        self.assertEqual(choose_setting([base, improved]), improved)

    def test_interrupted_adapter_publication_is_recoverable(self):
        model = torch.nn.ModuleDict({'q_proj': torch.nn.Linear(3, 4), 'v_proj': torch.nn.Linear(3, 4)})
        targets = install(model, 2, 4)
        rr = SimpleNamespace(model=model, identity={'files_sha256': {'base': 'test'}},
                             config={'instruction': 'find bug'})
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / 'protocol.json').write_text('{}')
            folder = root / 'epoch1'
            folder.mkdir()
            (folder / 'adapter.safetensors').write_text('interrupted')
            save_adapter_atomic(rr, folder, {'rank': 2, 'alpha': 4}, targets)
            self.assertTrue((folder / 'adapter_config.json').exists())
            self.assertEqual(len(list(root.glob('epoch1.incomplete.*'))), 1)
            save_adapter_atomic(rr, folder, {'rank': 2, 'alpha': 4}, targets)
            with torch.no_grad():
                model['q_proj'].lora_b.add_(1.)
            with self.assertRaises(ValueError):
                save_adapter_atomic(rr, folder, {'rank': 2, 'alpha': 4}, targets)

    def test_interrupted_optimizer_checkpoint_keeps_previous_commit(self):
        model = torch.nn.ModuleDict({'q_proj': torch.nn.Linear(3, 4), 'v_proj': torch.nn.Linear(3, 4)})
        install(model, 2, 4)
        rr = SimpleNamespace(model=model)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad])
        with tempfile.TemporaryDirectory() as temp, patch.object(torch.cuda, 'get_rng_state_all', return_value=[]):
            path = Path(temp) / 'resume.pt'
            atomic_checkpoint(path, rr, optimizer, 1, 4, 1, [3.])
            previous = read(path.with_suffix('.json'))
            with patch('train_max_margin_distillation.save', side_effect=OSError('interrupted pointer')):
                with self.assertRaises(OSError):
                    atomic_checkpoint(path, rr, optimizer, 1, 8, 2, [3., 2.])
            self.assertEqual(read(path.with_suffix('.json')), previous)
            state = path.parent / previous['path']
            self.assertEqual(hashlib.sha256(state.read_bytes()).hexdigest(), previous['sha256'])

    def test_selection_locks_best_student_even_when_baseline_remains_better(self):
        cfg = {'seeds': [1, 2], 'learning_rates': [2e-5, 5e-5], 'epochs': 1,
               'selection_policy': 'two-seed mean'}
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            save(out / 'protocol.json', {'config': cfg})
            psha = hashlib.sha256((out / 'protocol.json').read_bytes()).hexdigest()
            save(out / 'evaluations/base_validation/summary.json',
                 {'methods': {'C': {'Top1': .8, 'MAP@10': .7}}})
            for seed in cfg['seeds']:
                for lr in cfg['learning_rates']:
                    name = trial_name(seed, lr)
                    dest = out / 'trials' / name
                    save(dest / 'summary.json', {'status': 'completed'})
                    save(dest / 'protocol.json', {'protocol_sha256': psha, 'initial_adapter_sha256': str(seed)})
                    save(dest / 'epoch1_order.json', [seed, 'same-for-both-rates'])
                    (dest / 'epoch1').mkdir()
                    (dest / 'epoch1/adapter.safetensors').write_bytes(name.encode())
                    score = (.9 if seed == 1 else .3) if lr == 2e-5 else .7
                    save(out / 'evaluations' / f'{name}_epoch1' / 'summary.json',
                         {'reports': 400, 'methods': {'C': {'Top1': score, 'MAP@10': .6}}})
            with patch.object(controller, 'verify', return_value={'config': cfg}):
                selected = controller.select(out)
            self.assertEqual(selected['selected']['kind'], 'base')
            self.assertEqual(selected['best_student']['learning_rate'], 5e-5)
            self.assertEqual({m['seed'] for m in selected['models']}, {1, 2})


if __name__ == '__main__':
    unittest.main()
