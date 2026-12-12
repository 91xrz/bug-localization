"""Checks for joint-only evaluation, current-Max baselines and locked test access."""
import copy
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments'), str(ROOT / 'scripts/analysis')]
import evaluate_joint_margin_distillation as ev
import analyze_joint_margin_distillation as analysis
from bug_localization.evidence_packets import file_packets
from train_c_lora import adapter_params


class FakeReranker:
    def __init__(self):
        self.config = {'model_path': 'models/Qwen3-Reranker-0.6B', 'instruction': 'test instruction',
                       'max_tokens': 1536, 'batch_size': 2}
        self.identity = {'files_sha256': {'model.safetensors': 'base'}, 'score': 'yes-no', 'dtype': 'float32'}
        self.model = torch.nn.Linear(1, 1)
        with torch.no_grad():
            self.model.weight.fill_(1.)
            self.model.bias.zero_()
        self.model.q_proj = torch.nn.Module()
        self.model.q_proj.lora_a = torch.nn.Parameter(torch.ones(1))
        self.model.q_proj.lora_b = torch.nn.Parameter(torch.zeros(1))
        self.calls = []

    def score(self, query, documents):
        self.calls.append((query, list(documents), dict(self.config)))
        return [{'score': 100. if d.startswith('File: f1.py\n') else 0.,
                 'probability': .5, 'input_tokens': 30} for d in documents]


class JointMarginEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.seed = 20261203
        self.config = {'instruction': 'test instruction'}
        self.row = self.make_row(1)

    def tearDown(self):
        self.tmp.cleanup()

    def make_row(self, position, split='validation', failed=False):
        paths = [] if failed else [f'f{i}.py' for i in range(12)]
        docs = [{'chunk_id': f'c{i}', 'file_path': p, 'embedding_text': f'code {i}'}
                for i, p in enumerate(paths)]
        status = 'failed' if failed else 'ok'
        inp = {'status': status, 'query': 'bug report', 'new_order': paths,
               'documents': docs, 'packets': file_packets(docs)}
        inp_file = self.folder / f'input{position}.json'
        ev.save(inp_file, inp)
        manifest = {'student_sha256': 'fixed-Max-seed03'}
        manifest_file = self.folder / f'max_manifest{position}.json'
        ev.save(manifest_file, manifest)
        identity = {'id': f'project#{position}@before', 'position': position, 'dataset_row': position - 1,
                    'repository': 'project', 'issue_id': position, 'before_fix_sha': 'before',
                    'status': status, 'gold': ['f1.py', 'missing_gold.py']}
        max_scores = dict.fromkeys(paths, 0.)
        prior = dict.fromkeys(paths, 0.)
        source = {**identity, 'input_sha256': ev.sha256_file(inp_file), 'manifest_sha256': ev.digest(manifest),
                  'max_scores': max_scores, 'prior': prior, 'orders': {'Max': paths, 'C': paths},
                  'chunk_scores': [{'chunk_id': d['chunk_id'], 'file_path': d['file_path'], 'score': 0.,
                                    'input_tokens': 10} for d in docs],
                  'joint_scores': [{'file_path': p['file_path'], 'score': 0.,
                                    'packet_sha256': ev.packet_hash(inp['query'], p)}
                                   for p in inp['packets'] if p['file_path'] in paths[:10]]}
        source_file = self.folder / f'max_case{position}.json'
        ev.save(source_file, source)
        return {**identity, 'split': split, 'paths': paths, 'head': paths[:10], 'max_order': paths,
                'max_scores': max_scores, 'prior': prior, 'baseline_joint_scores': dict.fromkeys(paths[:10], 0.),
                'baseline_final_order': paths, 'max_hard': not failed,
                'joint_hard': None if split == 'test' else not failed,
                'teacher_joint_scores': {}, 'teacher_final_order': [], 'pairs': [],
                'input_file': str(inp_file), 'input_sha256': ev.sha256_file(inp_file),
                'fixed_max_seed': self.seed, 'fixed_max_student_sha256': 'fixed-Max-seed03',
                'fixed_max_source_selection_sha256': 'original-Max-selection',
                'max_source_case_file': str(source_file), 'max_source_case_sha256': ev.sha256_file(source_file),
                'max_source_manifest_file': str(manifest_file),
                'max_source_manifest_sha256': ev.sha256_file(manifest_file),
                'max_source_manifest_digest': ev.digest(manifest)}

    def lock_model(self, rr):
        folder = self.folder / 'adapter'
        folder.mkdir()
        save_file({k: p.detach().cpu() for k, p in adapter_params(rr.model).items()}, str(folder / 'adapter.safetensors'))
        ev.save(self.folder / 'protocol.json', {'config': self.config})
        ev.save(self.folder / 'selection_locked.json', {
            'protocol_sha256': ev.sha256_file(self.folder / 'protocol.json'), 'locked_unix': 0.,
            'models': [{'seed': self.seed, 'adapter_path': str(folder),
                        'adapter_sha256': ev.sha256_file(folder / 'adapter.safetensors'),
                        'fixed_max_student_sha256': 'fixed-Max-seed03',
                        'fixed_max_source_selection_sha256': 'original-Max-selection',
                        'joint_student_sha256': ev.student_fingerprint(rr)}]})
        rr._joint_adapter_path = str(folder)
        return folder

    def test_scores_only_fixed_canonical_head_and_resumes_exactly(self):
        rr = FakeReranker()
        summary = ev.evaluate(rr, [self.row], self.folder, 'epoch1', 'cpu', self.config, self.seed)
        again = ev.evaluate(rr, [self.row], self.folder, 'epoch1', 'cpu', self.config, self.seed)
        self.assertEqual(len(rr.calls), 1)
        self.assertEqual(len(rr.calls[0][1]), 10)
        self.assertEqual(rr.calls[0][2]['max_tokens'], 4096)
        self.assertEqual(rr.config['max_tokens'], 1536)
        self.assertTrue(rr.model.training)
        self.assertEqual(summary['methods'], again['methods'])
        self.assertEqual(summary['methods']['C']['Top1'], 1.)
        self.assertEqual(summary['baseline_methods']['C']['Top1'], 0.)
        self.assertEqual(summary['methods']['C']['MAP@10'], .5)
        self.assertEqual(summary['baseline_methods']['C']['MAP@10'], .25)
        self.assertEqual(summary['paired_Top1']['corrected'], 1)
        case = ev.read(self.folder / 'evaluations/epoch1/cases/0001.json')
        self.assertEqual(case['orders']['C'][10:], self.row['max_order'][10:])
        self.assertEqual(set(case['orders']['C'][:10]), set(self.row['head']))
        self.assertEqual(summary['methods']['C']['Top10'], summary['baseline_methods']['C']['Top10'])
        self.assertEqual(summary['methods']['C']['Recall@10'], summary['baseline_methods']['C']['Recall@10'])

    def test_changed_model_cannot_resume(self):
        rr = FakeReranker()
        ev.evaluate(rr, [self.row], self.folder, 'same', 'cpu', self.config, self.seed)
        with torch.no_grad():
            rr.model.q_proj.lora_b.add_(1.)
        with self.assertRaisesRegex(ValueError, 'another model'):
            ev.evaluate(rr, [self.row], self.folder, 'same', 'cpu', self.config, self.seed)

    def test_test_failure_keeps_zero_in_full_denominator_and_avoids_scoring(self):
        rr = FakeReranker()
        good = self.make_row(2, 'test')
        failed = self.make_row(1274, 'test', failed=True)
        self.lock_model(rr)
        summary = ev.evaluate(rr, [good, failed], self.folder, 'test_seed20261203', 'cpu', self.config, self.seed)
        self.assertEqual(summary['reports'], 2)
        self.assertEqual(summary['successful'], 1)
        self.assertEqual(summary['methods']['C']['Top1'], .5)
        self.assertEqual(len(rr.calls), 1)
        self.assertNotIn('joint_hard', summary['groups'])
        self.assertEqual(summary['groups']['old_max_ordinary']['methods']['C']['Top1'], 0.)

    def test_test_requires_lock_same_seed_and_exact_loaded_weights(self):
        rr = FakeReranker()
        row = self.make_row(2, 'test')
        with self.assertRaisesRegex(ValueError, 'frozen selection'):
            ev.evaluate(rr, [row], self.folder, 'premature', 'cpu', self.config, self.seed)
        adapter = self.lock_model(rr)
        ev.validate_test_selection(self.folder, adapter, self.seed, [row])
        wrong = {**row, 'fixed_max_seed': 20261204}
        with self.assertRaisesRegex(ValueError, 'fixed Max seed'):
            ev.validate_test_selection(self.folder, adapter, self.seed, [wrong])
        with torch.no_grad():
            rr.model.q_proj.lora_b.add_(.1)
        with self.assertRaisesRegex(ValueError, 'Loaded adapter tensors'):
            ev.evaluate(rr, [row], self.folder, 'changed', 'cpu', self.config, self.seed)

    def test_test_teacher_labels_are_rejected(self):
        row = self.make_row(2, 'test')
        row['joint_hard'] = True
        with self.assertRaisesRegex(ValueError, 'joint-teacher'):
            ev.load_row(row, self.seed)

    def test_corrupt_packet_or_fixed_max_source_is_rejected(self):
        inp = ev.read(self.row['input_file'])
        inp['packets'][0]['document'] += ' changed'
        ev.save(self.row['input_file'], inp)
        with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
            ev.load_row(self.row, self.seed)
        row = self.make_row(3)
        row['max_scores']['f0.py'] = 10.
        with self.assertRaisesRegex(ValueError, 'Fixed Max'):
            ev.load_row(row, self.seed)

    def test_head_coverage_and_stable_fusion_ties(self):
        self.assertEqual(ev.fused_order(self.row, self.row['baseline_joint_scores']), self.row['max_order'])
        scores = {**self.row['baseline_joint_scores'], 'f11.py': 999.}
        with self.assertRaisesRegex(ValueError, 'fixed head'):
            ev.fused_order(self.row, scores)
        scores = dict(self.row['baseline_joint_scores'])
        scores['f1.py'] = float('nan')
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            ev.fused_order(self.row, scores)

    def test_finite_case_corruption_is_rejected_on_resume(self):
        rr = FakeReranker()
        ev.evaluate(rr, [self.row], self.folder, 'resume', 'cpu', self.config, self.seed)
        path = self.folder / 'evaluations/resume/cases/0001.json'
        case = ev.read(path)
        case['joint_scores'][0]['score'] = 999.
        ev.save(path, case)
        with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
            ev.evaluate(rr, [self.row], self.folder, 'resume', 'cpu', self.config, self.seed)

    def test_independent_metrics_use_all_gold_and_zero_failure(self):
        self.assertEqual(analysis.independent_metrics(['a'], ['a', 'outside'])['MAP@10'], .5)
        self.assertEqual(analysis.independent_metrics([], ['a'])['Top1'], 0)
        self.assertEqual(analysis.independent_order(self.row, self.row['baseline_joint_scores']), self.row['max_order'])

    def test_two_seed_mean_uses_each_current_baseline_and_preserves_failures(self):
        def result(old, new):
            return {'metrics': {'Max': analysis.independent_metrics(['a'], ['a']),
                                'C': analysis.independent_metrics(['a'] if new else [], ['a'])},
                    'baseline_metrics': {'Max': analysis.independent_metrics(['a'], ['a']),
                                         'C': analysis.independent_metrics(['a'] if old else [], ['a'])}}
        cases = [{'id': 'one', 'status': 'ok', 'models': {'seed20261203': result(False, True),
                                                         'seed20261204': result(True, False)}},
                 {'id': 'failed', 'status': 'failed', 'models': {'seed20261203': result(False, False),
                                                               'seed20261204': result(False, False)}}]
        summary = analysis.summarize_cases(cases)
        self.assertEqual(summary['reports'], 2)
        self.assertEqual(summary['models']['seed20261203']['delta']['Top1'], .5)
        self.assertEqual(summary['models']['seed20261204']['delta']['Top1'], -.5)
        self.assertEqual(summary['models']['seed_mean']['delta']['Top1'], 0.)
        self.assertEqual(summary['models']['seed_mean']['methods']['C']['Top1'], .25)
        self.assertEqual(summary['models']['seed20261203']['paired_Top1']['corrected'], 1)
        self.assertEqual(summary['models']['seed20261204']['paired_Top1']['regressed'], 1)

    def test_independent_audit_detects_wrong_baseline_and_corrupt_metrics(self):
        rr = FakeReranker()
        row = self.make_row(2, 'test')
        self.lock_model(rr)
        ev.evaluate(rr, [row], self.folder, 'audit', 'cpu', self.config, self.seed)
        case = ev.read(self.folder / 'evaluations/audit/cases/0002.json')
        manifest = ev.read(self.folder / 'evaluations/audit/manifest.json')
        inp, packets = ev.load_row(row, self.seed)
        analysis.audit_evaluation(case, row, ev.digest(manifest), inp, packets)
        case['baseline_metrics']['C']['Top1'] = 1.
        with self.assertRaisesRegex(ValueError, 'Metric differs'):
            analysis.audit_evaluation(case, row, ev.digest(manifest), inp, packets)


if __name__ == '__main__':
    unittest.main()
