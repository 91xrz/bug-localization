"""Behavioral checks for the frozen validation-only joint-4B extension."""
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
import run_max_margin_joint4b as run


class Joint4BRunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ext = Path(self.tmp.name)
        self.identity = {'files_sha256': {'model-00001-of-00002.safetensors': 'frozen-part1',
                                          'model-00002-of-00002.safetensors': 'frozen-part2'},
                         'score': 'logit(yes) - logit(no)', 'dtype': 'torch.bfloat16'}
        self.model_file = self.ext / 'original4b_model.json'
        run.save(self.model_file, self.identity)
        self.model_sha = run.sha256_file(self.model_file)
        self.factories, self.calls = [], []

    def tearDown(self):
        self.tmp.cleanup()

    def prepare_fixture(self, reports=1, all_cached=False):
        plan = []
        tracked = {str(self.model_file): self.model_sha}
        for i in range(1, reports + 1):
            packets = [{'file_path': 'a.py', 'chunk_ids': ['a'], 'document': f'joint A report{i}'},
                       {'file_path': 'b.py', 'chunk_ids': ['b'], 'document': f'joint B report{i}'}]
            inp = {'query': f'report{i}', 'packets': packets,
                   'documents': [{'embedding_text': 'chunk-only input must never be scored'}]}
            path = self.ext / 'inputs' / f'{i:04d}.json'
            run.save(path, inp)
            sha = run.sha256_file(path)
            tracked[str(path)] = sha
            hashes = {p['file_path']: run.packet_hash(inp['query'], p) for p in packets}
            cached = {'a.py': {'file_path': 'a.py', 'score': -2., 'packet_sha256': hashes['a.py'],
                               'source': 'historical_4B', 'source_case_sha256': 'historical-score'}}
            if all_cached:
                cached['b.py'] = {'file_path': 'b.py', 'score': 3., 'packet_sha256': hashes['b.py'],
                                  'source': 'historical_4B', 'source_case_sha256': 'historical-score'}
            plan.append({'id': f'repo#{i}@before', 'position': i, 'input_file': str(path),
                         'input_sha256': sha, 'required_paths': ['a.py', 'b.py'],
                         'packet_hashes': hashes, 'cached_scores': cached,
                         'missing_paths': [] if all_cached else ['b.py'],
                         'students': {'seed20261203': {}, 'seed20261204': {}}})
        run.save(self.ext / 'plan.json', plan)
        protocol = {'config': {'model_path': 'models/Qwen3-Reranker-4B', 'max_tokens': 4096,
                               'batch_size': 4, 'device': 'cuda:0', 'instruction': 'fixed instruction'},
                    'teacher_model_identity_file': str(self.model_file),
                    'teacher_model_identity_sha256': self.model_sha,
                    'files_sha256': tracked, 'plan_sha256': run.sha256_file(self.ext / 'plan.json')}
        run.save(self.ext / 'protocol.json', protocol)
        self.plan = plan
        self.protocol_sha = run.sha256_file(self.ext / 'protocol.json')

    def factory(self, root, config):
        self.factories.append(copy.deepcopy(config))
        def score(query, documents):
            self.calls.append((query, documents))
            self.assertTrue(all(d.startswith('joint ') for d in documents))
            return [{'score': 7.5, 'input_tokens': 120, 'probability': .99} for _ in documents]
        return SimpleNamespace(identity=copy.deepcopy(self.identity), score=score,
                               model=SimpleNamespace(named_parameters=lambda: []))

    def execute(self, shard=0, shards=1):
        with patch('bug_localization.sharded_reranking.ShardedLocalReranker', self.factory):
            run.worker(self.ext, shard, shards, 'cpu')

    def result(self, position=1):
        path = self.ext / 'joint_scores' / f'{position:04d}.json'
        return run.checked(path, path.with_suffix('.sha256').read_text().strip())

    def test_only_missing_joint_packets_are_scored_once_for_both_seed_heads(self):
        self.prepare_fixture()
        self.execute()
        result = self.result()
        self.assertEqual(self.calls, [('report1', ['joint B report1'])])
        self.assertEqual(self.factories[0]['max_tokens'], 4096)
        self.assertEqual(self.factories[0]['batch_size'], 4)
        self.assertEqual(result['scores']['a.py'], self.plan[0]['cached_scores']['a.py'])
        self.assertEqual(result['scores']['b.py']['score'], 7.5)
        self.assertEqual(result['fresh'], 1)
        self.assertEqual(result['reused'], 1)
        self.assertEqual(set(result['scores']), {'a.py', 'b.py'})

    def test_complete_resume_performs_no_model_loading_or_inference(self):
        self.prepare_fixture()
        self.execute()
        first = self.result()
        with patch('bug_localization.sharded_reranking.ShardedLocalReranker',
                   side_effect=AssertionError('Resume must not load the teacher')):
            run.worker(self.ext, 0, 1, 'cpu')
        self.assertEqual(self.result(), first)
        self.assertEqual(len(self.calls), 1)

    def test_fully_cached_report_never_loads_a_model(self):
        self.prepare_fixture(all_cached=True)
        with patch('bug_localization.sharded_reranking.ShardedLocalReranker',
                   side_effect=AssertionError('Cached report must not load the teacher')):
            run.worker(self.ext, 0, 1, 'cpu')
        self.assertEqual(self.result()['fresh'], 0)

    def test_two_shards_own_disjoint_reports_and_share_one_union_per_report(self):
        self.prepare_fixture(reports=4)
        self.execute(0, 2)
        self.assertEqual({p.name for p in (self.ext / 'joint_scores').glob('*.json')}, {'0001.json', '0003.json'})
        self.execute(1, 2)
        self.assertEqual({p.name for p in (self.ext / 'joint_scores').glob('*.json')},
                         {'0001.json', '0002.json', '0003.json', '0004.json'})
        self.assertEqual(len(self.calls), 4)
        self.assertEqual(len(self.factories), 2)

    def test_model_identity_and_adapted_teacher_are_rejected(self):
        self.prepare_fixture()
        def wrong_identity(root, config):
            result = self.factory(root, config)
            result.identity['files_sha256']['model-00001-of-00002.safetensors'] = 'different-weights'
            return result
        with patch('bug_localization.sharded_reranking.ShardedLocalReranker', wrong_identity):
            with self.assertRaisesRegex(ValueError, 'differs from historical'):
                run.worker(self.ext, 0, 1, 'cpu')
        def adapted(root, config):
            result = self.factory(root, config)
            result.model.named_parameters = lambda: [('layer.lora_b', None)]
            return result
        with patch('bug_localization.sharded_reranking.ShardedLocalReranker', adapted):
            with self.assertRaisesRegex(ValueError, 'must be unadapted'):
                run.worker(self.ext, 0, 1, 'cpu')

    def test_changed_input_or_checkpoint_checksum_fails_before_resume(self):
        self.prepare_fixture()
        self.execute()
        path = self.ext / 'joint_scores/0001.json'
        value = run.read(path)
        value['scores']['b.py']['score'] += 1
        run.save(path, value)
        with self.assertRaisesRegex(ValueError, 'Frozen file changed'):
            self.execute()
        path.with_suffix('.sha256').write_text(run.sha256_file(path))
        source = Path(self.plan[0]['input_file'])
        source.write_text(source.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'Frozen source changed'):
            self.execute()

    def test_resume_checks_required_head_inventory_and_protected_historical_scores(self):
        self.prepare_fixture()
        self.execute()
        original = self.result()
        for change, message in [
                (lambda v: v['scores'].pop('b.py'), 'Incomplete teacher joint'),
                (lambda v: v['scores']['a.py'].update(score=42.), 'Cached teacher score mutated'),
                (lambda v: v['scores']['b.py'].update(packet_sha256='wrong'), 'input/score changed'),
                (lambda v: v.update(required_paths=['a.py']), 'required_paths')]:
            value = copy.deepcopy(original)
            change(value)
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                run.check_result(value, self.plan[0], self.protocol_sha, self.model_sha, self.identity)

    def test_resume_requires_fresh_teacher_provenance_and_exact_work_counts(self):
        self.prepare_fixture()
        self.execute()
        original = self.result()
        run.check_result(original, self.plan[0], self.protocol_sha, self.model_sha, self.identity)
        for change in [lambda v: v['scores']['b.py'].update(source='fresh_0.6B'),
                       lambda v: v['scores']['b.py'].update(fresh_model_identity_sha256='wrong'),
                       lambda v: v.update(fresh=0), lambda v: v.update(reused=0)]:
            value = copy.deepcopy(original)
            change(value)
            with self.assertRaises(ValueError):
                run.check_result(value, self.plan[0], self.protocol_sha, self.model_sha, self.identity)
        fresh_identity = Path(original['scores']['b.py']['fresh_model_identity_file'])
        fresh_identity.unlink()
        with self.assertRaises((ValueError, FileNotFoundError)):
            run.check_result(original, self.plan[0], self.protocol_sha, self.model_sha, self.identity)

    def test_partial_checkpoint_without_checksum_is_recomputed_safely(self):
        self.prepare_fixture()
        self.execute()
        path = self.ext / 'joint_scores/0001.json'
        value = run.read(path)
        value['scores']['b.py']['score'] = 999.
        run.save(path, value)
        path.with_suffix('.sha256').unlink()
        self.execute()
        self.assertEqual(self.result()['scores']['b.py']['score'], 7.5)
        self.assertEqual(len(self.calls), 2)

    def test_nonfinite_fresh_teacher_score_is_not_written_as_a_completed_case(self):
        self.prepare_fixture()
        def invalid_factory(root, config):
            result = self.factory(root, config)
            result.score = lambda query, documents: [{'score': float('nan')} for _ in documents]
            return result
        with patch('bug_localization.sharded_reranking.ShardedLocalReranker', invalid_factory):
            with self.assertRaisesRegex(ValueError, 'input/score changed'):
                run.worker(self.ext, 0, 1, 'cpu')
        self.assertFalse((self.ext / 'joint_scores/0001.json').exists())

    def test_student_manifest_freezes_encoding_configuration_and_implementation(self):
        rows, config, label = [{'id': 'test'}], {'instruction': 'original'}, 'locked_epoch3'
        manifest = {'rows_sha256': run.digest(rows), 'label': label, 'formula': '.75z+.25u+4p',
                    'head': 10, 'chunk_max_tokens': 1536, 'joint_max_tokens': 4096,
                    'config_sha256': run.digest(config),
                    'evaluator_sha256': run.sha256_file(ROOT / 'scripts/experiments/evaluate_max_margin_distillation.py'),
                    'scorer_sha256': run.sha256_file(ROOT / 'src/bug_localization/reranking.py')}
        run.validate_manifest(manifest, rows, label, config)
        for key, value in [('chunk_max_tokens', 4096), ('joint_max_tokens', 8192),
                           ('config_sha256', 'different'), ('evaluator_sha256', 'different'),
                           ('scorer_sha256', 'different'), ('head', 20)]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, 'configuration/implementation changed'):
                run.validate_manifest({**manifest, key: value}, rows, label, config)

    def test_student_validation_reconstructs_max_and_rejects_changed_head(self):
        paths = ['a.py', 'b.py', 'c.py']
        row = {'id': 'repo#1@before', 'position': 1, 'dataset_row': 0, 'repository': 'repo',
               'issue_id': 1, 'before_fix_sha': 'before', 'status': 'ok', 'hard': True,
               'gold': ['b.py'], 'paths': paths, 'prior': dict.fromkeys(paths, 0.), 'input_sha256': 'input'}
        manifest = {'student_sha256': 'frozen-student'}
        chunks = [{'chunk_id': 'a1', 'file_path': 'a.py', 'score': -10.},
                  {'chunk_id': 'a2', 'file_path': 'a.py', 'score': 2.},
                  {'chunk_id': 'b1', 'file_path': 'b.py', 'score': 2.},
                  {'chunk_id': 'c1', 'file_path': 'c.py', 'score': 0.}]
        joint = [{'file_path': p, 'score': 0.} for p in paths]
        case = {k: row[k] for k in ('id', 'position', *run.IDENTITY, 'hard', 'gold', 'status')}
        case.update(row_sha256=run.digest(row), manifest_sha256=run.digest(manifest),
                    input_sha256='input', prior=row['prior'], chunk_scores=chunks, joint_scores=joint,
                    max_scores={'a.py': 2., 'b.py': 2., 'c.py': 0.}, orders={'Max': paths, 'C': paths},
                    metrics={stage: run.metric_values(paths, row['gold']) for stage in ('Max', 'C')})
        self.assertEqual(run.validate_student(row, case, manifest), paths)
        case['orders']['Max'] = ['b.py', 'a.py', 'c.py']
        with self.assertRaisesRegex(ValueError, 'Max does not reproduce'):
            run.validate_student(row, case, manifest)


if __name__ == '__main__':
    unittest.main()
