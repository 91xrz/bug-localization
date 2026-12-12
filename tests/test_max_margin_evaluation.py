"""Integration checks for new-head evaluation with a separate frozen scorer."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
import evaluate_max_margin_distillation as ev
from bug_localization.evidence_packets import file_packets


class FakeReranker:
    def __init__(self, config=None, joint=False):
        self.config = {'model_path': 'models/Qwen3-Reranker-0.6B',
                       'instruction': 'test instruction', 'max_tokens': 1536,
                       'batch_size': 16, **(config or {})}
        self.identity = {'files_sha256': {'model.safetensors': 'fixed-base'},
                         'score': 'yes-no', 'dtype': 'torch.float32'}
        self.model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.model.weight.fill_(1.)
            self.model.bias.zero_()
        self.joint = joint
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, list(documents), dict(self.config)))
        values = []
        for document in documents:
            if self.joint:
                # Joint evidence favors f10, while the student Max favors f11.
                score = 100. if document.startswith('File: f10.py\n') else -100.
            else:
                score = float(document.removeprefix('code '))
            values.append({'score': score, 'probability': .5, 'input_tokens': 20})
        return values


class MaxMarginEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.config = {'instruction': 'test instruction', 'reuse_historical_joint': False}
        paths = [f'f{i}.py' for i in range(12)]
        docs = [{'chunk_id': f'c{i}', 'file_path': p, 'embedding_text': f'code {i}'}
                for i, p in enumerate(paths)]
        self.inp = {'status': 'ok', 'query': 'report', 'documents': docs,
                    'packets': file_packets(docs)}
        self.row = {'id': 'project#1@before', 'position': 1, 'dataset_row': 0,
                    'repository': 'project', 'issue_id': 1, 'before_fix_sha': 'before',
                    'status': 'ok', 'hard': True, 'gold': ['f10.py'], 'paths': paths,
                    'prior': dict.fromkeys(paths, 0.), 'base_order': paths,
                    'base_final_order': paths, 'input_file': str(self.folder / 'input.json')}
        ev.save(Path(self.row['input_file']), self.inp)
        self.row['input_sha256'] = ev.sha256_file(Path(self.row['input_file']))

    def tearDown(self):
        self.tmp.cleanup()

    def historical(self, provider, row, inp):
        return {p['file_path']: {'score': 0., 'packet_sha256': ev.packet_hash(inp['query'], p),
                                'source': 'fake_history'}
                for p in inp['packets'] if p['file_path'] in row['paths'][:10]}

    def test_new_head_scores_only_missing_packets_on_separate_base_and_retains_tail(self):
        student = FakeReranker()
        student.model.register_parameter('lora_b', torch.nn.Parameter(torch.ones(1)))
        base_models = []
        def factory(root, config):
            model = FakeReranker(config, joint=True)
            base_models.append(model)
            return model
        with patch.object(ev.JointScores, 'historical',
                          lambda provider, row, inp: self.historical(provider, row, inp)), \
                patch.object(ev, 'LocalReranker', factory):
            summary = ev.evaluate(student, [self.row], self.folder, 'epoch1', 'cpu', self.config)
            again = ev.evaluate(student, [self.row], self.folder, 'epoch1', 'cpu', self.config)
            ev.evaluate(student, [self.row], self.folder, 'epoch2', 'cpu', self.config)
        self.assertEqual(summary['methods']['Max']['Top1'], 0.)
        self.assertEqual(summary['methods']['C']['Top1'], 1.)
        self.assertEqual(summary['joint_counts'], {'fresh': 2, 'reused': 8})
        self.assertEqual(again['methods'], summary['methods'])
        self.assertEqual(summary['transitions']['C']['corrected'], 1)
        self.assertEqual(len(base_models), 1)
        self.assertEqual(len(student.calls), 2)  # Exact resume does not re-infer.
        self.assertEqual(student.calls[0][2]['max_tokens'], 1536)
        self.assertEqual(base_models[0].calls[0][2]['max_tokens'], 4096)
        self.assertEqual(len(base_models[0].calls[0][1]), 2)
        self.assertTrue(student.model.training)
        case = ev.read(self.folder / 'evaluations/epoch1/cases/0001.json')
        self.assertEqual(case['orders']['Max'][:2], ['f11.py', 'f10.py'])
        self.assertEqual(case['orders']['C'][0], 'f10.py')
        self.assertEqual(case['orders']['Max'][10:], case['orders']['C'][10:])
        self.assertEqual(set(case['orders']['Max'][:10]), set(case['orders']['C'][:10]))

    def test_changed_in_memory_student_cannot_resume_an_old_label(self):
        student = FakeReranker()
        def factory(root, config):
            return FakeReranker(config, joint=True)
        with patch.object(ev, 'LocalReranker', factory):
            ev.evaluate(student, [self.row], self.folder, 'same', 'cpu', self.config)
            with torch.no_grad():
                student.model.weight.add_(.1)
            with self.assertRaisesRegex(ValueError, 'another model'):
                ev.evaluate(student, [self.row], self.folder, 'same', 'cpu', self.config)

    def test_failure_is_zero_and_remains_in_denominator(self):
        failed = copy.deepcopy(self.row)
        failed.update(id='project#2@before', position=2, dataset_row=1, issue_id=2,
                      status='failed', hard=False, paths=[], base_order=[], base_final_order=[], prior={},
                      input_file=str(self.folder / 'failed.json'))
        ev.save(Path(failed['input_file']), {'status': 'failed', 'documents': [], 'packets': []})
        failed['input_sha256'] = ev.sha256_file(Path(failed['input_file']))
        with patch.object(ev, 'LocalReranker', lambda root, cfg: FakeReranker(cfg, joint=True)):
            summary = ev.evaluate(FakeReranker(), [self.row, failed], self.folder, 'fail', 'cpu', self.config)
        self.assertEqual(summary['reports'], 2)
        self.assertEqual(summary['successful'], 1)
        self.assertEqual(summary['methods']['C']['Top1'], .5)
        self.assertEqual(summary['groups']['ordinary']['methods']['C']['MAP@10'], 0.)
        self.assertEqual(summary['groups']['hard']['methods']['C']['Top1'], 1.)

    def test_corrupt_joint_packet_is_rejected_before_scoring(self):
        inp = copy.deepcopy(self.inp)
        inp['packets'][0]['document'] += ' changed code'
        ev.save(Path(self.row['input_file']), inp)
        self.row['input_sha256'] = ev.sha256_file(Path(self.row['input_file']))
        with self.assertRaisesRegex(ValueError, 'Joint documents differ'):
            ev.load_input(self.row)

    def test_joint_factory_rejects_an_accidentally_adapted_model(self):
        def factory(root, config):
            model = FakeReranker(config, joint=True)
            model.model.register_parameter('lora_b', torch.nn.Parameter(torch.ones(1)))
            return model
        with patch.object(ev, 'LocalReranker', factory), self.assertRaisesRegex(ValueError, 'must not contain'):
            ev.evaluate(FakeReranker(), [self.row], self.folder, 'bad_joint', 'cpu', self.config)

    def test_cached_joint_content_change_and_nonfinite_scores_are_rejected(self):
        provider = ev.JointScores(self.folder, 'cpu', self.config, FakeReranker().identity,
                                  factory=lambda root, cfg: FakeReranker(cfg, joint=True))
        provider.get(self.row, self.inp, ['f11.py'])
        path = next((self.folder / 'joint_cache').glob('*/*.json'))
        stored = ev.read(path)
        stored['scores']['f11.py']['packet_sha256'] = 'wrong'
        del stored['content_sha256']
        stored['content_sha256'] = ev.digest(stored)
        ev.save(path, stored)
        with self.assertRaisesRegex(ValueError, 'Cached joint input differs'):
            provider.get(self.row, self.inp, ['f11.py'])
        provider.close()

    def test_changed_finite_cached_score_is_detected_by_content_checksum(self):
        provider = ev.JointScores(self.folder, 'cpu', self.config, FakeReranker().identity,
                                  factory=lambda root, cfg: FakeReranker(cfg, joint=True))
        provider.get(self.row, self.inp, ['f11.py'])
        path = next((self.folder / 'joint_cache').glob('*/*.json'))
        stored = ev.read(path)
        stored['scores']['f11.py']['score'] = 987.
        ev.save(path, stored)
        with self.assertRaisesRegex(ValueError, 'content checksum'):
            provider.get(self.row, self.inp, ['f11.py'])
        provider.close()

    def test_test_gate_requires_selected_exact_adapter_and_digest(self):
        adapter = self.folder / 'selected_adapter'
        adapter.mkdir()
        (adapter / 'adapter.safetensors').write_bytes(b'selected weights')
        with self.assertRaisesRegex(ValueError, 'frozen selection'):
            ev.validate_test_selection(self.folder, adapter)
        sha = hashlib.sha256(b'selected weights').hexdigest()
        ev.save(self.folder / 'selection_locked.json', {'models': [
            {'adapter_path': str(adapter), 'adapter_sha256': sha}]})
        ev.validate_test_selection(self.folder, adapter)
        (adapter / 'adapter.safetensors').write_bytes(b'different weights')
        with self.assertRaisesRegex(ValueError, 'not the frozen'):
            ev.validate_test_selection(self.folder, adapter)

    def test_test_gate_allows_frozen_base_selection_and_post_selection_base_control(self):
        with self.assertRaisesRegex(ValueError, 'frozen selection'):
            ev.validate_test_selection(self.folder, None, 'base_test')
        ev.save(self.folder / 'selection_locked.json',
                {'selected': {'epoch': 2}, 'models': [{'adapter_path': 'some_student'}]})
        ev.validate_test_selection(self.folder, None, 'base_test')
        with self.assertRaisesRegex(ValueError, 'neither the selected base'):
            ev.validate_test_selection(self.folder, None, 'student_test')
        ev.save(self.folder / 'selection_locked.json',
                {'selected': {'epoch': 0}, 'models': [{'adapter_path': None, 'adapter_sha256': None}]})
        ev.validate_test_selection(self.folder, None, 'selected_test')

    def test_equivalent_loader_score_descriptions_and_optional_metadata(self):
        a = {'files_sha256': {'model.safetensors': 'weights', 'tokenizer.json': 'vocab'},
             'score': 'logit(yes) - logit(no); probability = sigmoid(score)'}
        b = {'files_sha256': {**a['files_sha256'], 'chat_template.jinja': 'unused-template'},
             'score': 'logit(yes) - logit(no)'}
        self.assertEqual(ev.model_identity(a), ev.model_identity(b))
        b['files_sha256']['tokenizer.json'] = 'changed-vocab'
        self.assertNotEqual(ev.model_identity(a), ev.model_identity(b))


if __name__ == '__main__':
    unittest.main()
