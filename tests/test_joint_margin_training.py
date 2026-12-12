"""Joint-only encoding, real LoRA gradients and restart behavior."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization import joint_margin_training as joint
from bug_localization.evidence_packets import file_packets
from bug_localization.reranking import LocalReranker
from train_c_lora import install, adapter_params
import train_joint_margin_distillation as trainer


class TinyTokenizer:
    def __init__(self):
        self.calls = []

    def __call__(self, texts, **kwargs):
        self.calls.append((list(texts), kwargs))
        # Boundary-sensitive tokenization: encoding segments independently would
        # produce extra length-prefix tokens and fail the production comparison.
        return {'input_ids': [[len(text) % 127] + [ord(c) % 127 for c in text] for text in texts]}

    def pad(self, encoded, padding, return_tensors):
        rows = encoded['input_ids']
        length = max(map(len, rows))
        return {'input_ids': torch.tensor([[0] * (length - len(row)) + row for row in rows]),
                'attention_mask': torch.tensor([[0] * (length - len(row)) + [1] * len(row) for row in rows])}


class TinyLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(128, 4)
        self.q_proj = torch.nn.Linear(4, 4)
        self.v_proj = torch.nn.Linear(4, 4)
        self.readout = torch.nn.Linear(4, 2)
        self.seen_ids = []

    @property
    def device(self):
        return self.embedding.weight.device

    def forward(self, input_ids, attention_mask, **kwargs):
        self.seen_ids.extend([ids[mask.bool()].tolist() for ids, mask in zip(input_ids, attention_mask)])
        embedded = self.embedding(input_ids)
        mask = attention_mask[..., None]
        hidden = (embedded * mask).sum(1) / mask.sum(1)
        hidden = torch.tanh(self.q_proj(hidden)) * self.v_proj(hidden)
        return SimpleNamespace(logits=self.readout(hidden)[:, None, :])


def reranker():
    torch.manual_seed(73)
    return SimpleNamespace(tokenizer=TinyTokenizer(), model=TinyLM(), prefix=[125], suffix=[126],
                           yes_id=[1], no_id=[0], config={'instruction': 'locate fault',
                                                       'max_tokens': 4096, 'batch_size': 2})


class JointMarginTrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.path = self.folder / 'input.json'
        docs = [{'chunk_id': 'a2', 'file_path': 'a.py', 'embedding_text': 'second source fragment'},
                {'chunk_id': 'a1', 'file_path': 'a.py', 'embedding_text': 'first source fragment'},
                {'chunk_id': 'b1', 'file_path': 'b.py', 'embedding_text': 'other file'},
                {'chunk_id': 'c1', 'file_path': 'c.py', 'embedding_text': 'same margin file'},
                {'chunk_id': 'tail', 'file_path': 'tail.py', 'embedding_text': 'tail evidence'}]
        self.inp = {'status': 'ok', 'query': 'original report', 'documents': docs, 'packets': file_packets(docs)}
        self.path.write_text(json.dumps(self.inp))
        self.row = {'id': 'one', 'status': 'ok', 'input_file': str(self.path),
                    'input_sha256': hashlib.sha256(self.path.read_bytes()).hexdigest(),
                    'head': ['b.py', 'a.py', 'c.py', 'tail.py'],
                    'max_order': ['b.py', 'a.py', 'c.py', 'tail.py'],
                    'teacher_joint_scores': {'b.py': -2., 'a.py': 3., 'c.py': 3., 'tail.py': -9.},
                    'pairs': [{'left': 'b.py', 'right': 'a.py', 'target': -5., 'kind': 'gold_vs_competitor'},
                              {'left': 'a.py', 'right': 'c.py', 'target': 0., 'kind': 'coverage'}]}

    def tearDown(self):
        self.tmp.cleanup()

    def test_joint_training_token_ids_exactly_equal_actual_production_score_encoding(self):
        rr = reranker()
        group = joint.encode_group(rr, self.row)
        query, packets = joint.packet_inputs(self.row)
        rr.model.seen_ids.clear()
        LocalReranker.score(rr, query, [p['document'] for p in packets])
        self.assertEqual(rr.model.seen_ids, group['ids'])
        self.assertEqual(len(group['ids']), len(self.row['head']))
        self.assertEqual(group['file_chunks'], [[0], [1], [2], [3]])
        # Two source blocks form exactly one file input, in canonical ID order.
        a_text = next(text for text in rr.tokenizer.calls[0][0] if 'File: a.py\n' in text)
        self.assertLess(a_text.index('first source fragment'), a_text.index('second source fragment'))
        self.assertTrue(all(not call[1]['truncation'] for call in rr.tokenizer.calls))

    def test_signed_and_zero_teacher_margins_are_preserved_without_gold_filtering(self):
        self.row['gold'] = ['b.py']  # Teacher prefers the unlabelled a.py; retain the negative target.
        group = joint.encode_group(reranker(), self.row)
        self.assertEqual(group['pairs'], [(0, 1, -5.), (1, 2, 0.)])
        bad = copy.deepcopy(self.row)
        bad['pairs'][0]['target'] = 5.
        with self.assertRaisesRegex(ValueError, 'signed raw teacher margin'):
            joint.encode_group(reranker(), bad)

    def test_outside_head_duplicate_pairs_and_mutated_packet_are_rejected(self):
        for pairs, message in [
                ([{'left': 'unknown.py', 'right': 'a.py', 'target': 0.}], 'leaves the frozen'),
                (self.row['pairs'] + [{'left': 'a.py', 'right': 'b.py', 'target': 5.}], 'Duplicate unordered')]:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                joint.encode_group(reranker(), {**self.row, 'pairs': pairs})
        self.inp['packets'][0]['document'] += ' changed evidence'
        self.path.write_text(json.dumps(self.inp))
        self.row['input_sha256'] = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'Joint evidence differs'):
            joint.encode_group(reranker(), self.row)

    def test_oversized_packet_fails_without_silent_truncation(self):
        self.inp['query'] = 'q' * 4200
        self.path.write_text(json.dumps(self.inp))
        self.row['input_sha256'] = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, 'exceeds the frozen'):
            joint.encode_group(reranker(), self.row)

    def test_real_lora_parameter_gradients_match_full_graph_across_padded_microbatches(self):
        rr = reranker()
        install(rr.model, 2, 4)
        parameters = adapter_params(rr.model)
        group = {'ids': [[1, 2, 4], [3, 8], [5, 6, 7, 9], [10]],
                 'pairs': [(0, 1, -5.), (1, 2, 0.), (2, 3, 2.)]}
        direct_scores = joint.score_logits(rr, group['ids'])
        direct = joint.margin_mse(direct_scores, group['pairs'])
        (direct / 4).backward()
        expected = {name: p.grad.clone() for name, p in parameters.items()}
        rr.model.zero_grad(set_to_none=True)
        actual_loss = joint.replay_update(rr, group, budget=8, divisor=4)
        self.assertAlmostEqual(actual_loss, direct.item(), places=6)
        for name, param in parameters.items():
            torch.testing.assert_close(param.grad, expected[name], rtol=1e-5, atol=1e-7)
        self.assertGreater(sum(float(p.grad.square().sum()) for p in parameters.values()), 0.)
        self.assertTrue(all(p.grad is None for name, p in rr.model.named_parameters() if name not in parameters))

    def test_report_accumulation_is_equal_weight_even_with_different_pair_counts(self):
        scores = torch.nn.Parameter(torch.tensor([.1, .4, -.3]))
        groups = [{'ids': [[i] for i in range(3)], 'pairs': [(0, 1, -2.)]},
                  {'ids': [[i] for i in range(3)], 'pairs': [(0, 2, 3.), (1, 2, 0.), (0, 1, 1.)]}]
        direct = sum(joint.margin_mse(scores, g['pairs']) for g in groups) / 2
        expected, = torch.autograd.grad(direct, scores)
        with patch.object(joint, 'score_logits', lambda rr, ids: scores[[s[0] for s in ids]]):
            for group in groups:
                joint.replay_update(None, group, 3, divisor=2)
        torch.testing.assert_close(scores.grad, expected, rtol=0, atol=0)

    def test_profile_selects_eight_distinct_reports_including_long_inputs(self):
        groups = [{'id': str(i), 'ids': [[1] * (i + 1)], 'row': {'joint_hard': i % 2 == 0}} for i in range(10)]
        selected = trainer.profile_groups(groups)
        self.assertEqual(len({g['id'] for g in selected}), 8)
        self.assertEqual(selected[0]['id'], '9')
        self.assertTrue(any(g['row']['joint_hard'] for g in selected))
        self.assertTrue(any(not g['row']['joint_hard'] for g in selected))

    def test_original_joint_loader_never_loads_a_max_adapter(self):
        rr = reranker()
        rr.identity = {'files_sha256': {'base': 'original'}}
        cfg = {'model_path': 'models/Qwen3-Reranker-0.6B', 'joint_batch_size': 8, 'joint_max_tokens': 4096}
        protocol = {'config': cfg, 'model_files_sha256': rr.identity['files_sha256']}
        with patch.object(trainer, 'verify', return_value=protocol), \
                patch.object(trainer, 'ShardedLocalReranker', return_value=rr) as loader, \
                patch.object(trainer, 'load_adapter', side_effect=AssertionError('Must not initialize from any adapter')):
            result = trainer.load_model(self.folder, 'cpu')
            self.assertIs(result, rr)
            self.assertEqual(loader.call_args.args[1]['max_tokens'], 4096)
            install(rr.model, 2, 4)
            with self.assertRaisesRegex(ValueError, 'original unadapted'):
                trainer.load_model(self.folder, 'cpu')

    def test_checkpoint_restores_adapter_optimizer_and_rejects_progress_corruption(self):
        rr = reranker()
        install(rr.model, 2, 4)
        params = adapter_params(rr.model)
        opt = torch.optim.AdamW(params.values(), lr=2e-5)
        group = {'ids': [[1, 2], [3, 4]], 'pairs': [(0, 1, 2.)]}
        joint.replay_update(rr, group, 8)
        opt.step()
        original = trainer.tensor_hash(params)
        cfg = {'epochs': 3, 'accumulate_reports': 4}
        with patch.object(torch.cuda, 'get_rng_state_all', return_value=[]):
            trainer.atomic_checkpoint(self.folder / 'resume.pt', rr, opt, 1, 4, 1, [1.] * 4)
        with torch.no_grad():
            for p in params.values():
                p.add_(1.)
        self.assertEqual(trainer.restore_checkpoint(self.folder, rr, opt, params, cfg, 8), (1, 4, 1, [1.] * 4))
        self.assertEqual(trainer.tensor_hash(params), original)
        pointer = trainer.read(self.folder / 'resume.json')
        pointer['steps'] = 2
        trainer.save(self.folder / 'resume.json', pointer)
        with self.assertRaisesRegex(ValueError, 'pointer/state mismatch'):
            trainer.restore_checkpoint(self.folder, rr, opt, params, cfg, 8)


if __name__ == '__main__':
    unittest.main()
