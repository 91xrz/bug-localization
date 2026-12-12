"""Full-cohort evaluation and reuse audits, entirely CPU-only."""
import contextlib
import copy
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('capacity_full_analysis', ROOT/'scripts/analysis/analyze_reranker_capacity_full.py')
a = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(a)


def fixture(position, cached, cache_success_index=0):
    failed = position == 1274
    repository = ('psf/requests' if 501 <= position <= 577 else 'test/project'+str(position % 3))
    meta = {'position': position, 'dataset_row': position-1, 'repository': repository,
            'issue_id': position, 'before_fix_sha': 'test-source', 'query_sha256': 'test-query',
            'labels_sha256': 'test-labels'}
    order = [f'file{i:02d}.py' for i in range(50)] if not failed else []
    block_count = (138 if cache_success_index < 336 else 137) if cached else 50
    documents = [{'chunk_id': f'c{i:03d}', 'file_path': order[i % 50], 'embedding_text': 'code'}
                 for i in range(block_count)] if not failed else []
    partition = 'development500' if cached else 'remaining1794'
    inp = {**meta, 'partition': partition, 'status': 'failed' if failed else 'ok',
           'query': 'report' if order else '', 'new_order': order, 'documents': documents,
           'packets': a.independent_packets(documents)}
    feat = {**meta, 'partition': partition, 'status': inp['status'], 'gold': ['file00.py', 'missing.py'],
            'prior': dict.fromkeys(order, 0.)}
    chunk_scores = [{k: row[k] for k in ('chunk_id', 'file_path')} |
                    {'score': 0., 'probability': .5, 'input_tokens': 100} for row in documents]
    joint_scores = [{'file_path': path, 'score': 0., 'probability': .5, 'input_tokens': 200} for path in order[:10]]
    metrics = a.independent_metrics(order, feat['gold'])
    raw_metrics = {a.SOURCE_METRICS[key]: value for key, value in metrics.items()}
    feat['ab_metrics'] = raw_metrics
    plan = {**meta, 'partition': partition, 'status': inp['status'], 'input_sha256': 'input',
            'feature_sha256': 'feature', 'cache_position': position if cached else None}
    case = {**meta, 'partition': partition, 'status': inp['status'], 'arm': '4B',
            'input_sha256': 'input', 'feature_sha256': 'feature', 'protocol_sha256': 'protocol',
            'model_identity_sha256': 'model', 'reused_from500': cached, 'cache_origin': None,
            'chunk_scores': chunk_scores, 'joint_scores': joint_scores,
            'orders': {key: list(order) for key in ('AB', 'Max', 'ABC')},
            'metrics': {key: dict(raw_metrics) for key in ('AB', 'Max', 'ABC')},
            'timing': {'chunk_seconds': .1 if order else 0., 'joint_seconds': .02 if order else 0.,
                       'scoring_seconds': .12 if order else 0.},
            'peak_allocated_mib': 100. if order else 0., 'peak_reserved_mib': 120. if order else 0.}
    return plan, inp, feat, metrics, case


class FullCapacityAnalysisChecks(unittest.TestCase):
    def test_independent_ab_handles_small_pools_and_ties(self):
        features = {'a': [{'file_path': 'a', 'rank': 1, 'score': 1.}, {'file_path': 'b', 'rank': 2, 'score': 1.}],
                    'b': [{'file_path': 'b', 'rank': 1, 'score': 1.}, {'file_path': 'a', 'rank': 2, 'score': 1.}],
                    'anchor': {'a': 0., 'b': 0.}}
        order, prior = a.independent_ab(features)
        self.assertEqual(order, ['b', 'a'])
        self.assertEqual(prior, {'a': 0., 'b': 0.})
        features['anchor']['a'] = 1.
        self.assertEqual(a.independent_ab(features)[0], ['a', 'b'])

    def test_selected_chunks_start_with_a_then_distinct_b(self):
        rows_a = [{'file_path': 'a', 'top_chunk_ids': ['A', 'other']}]
        rows_b = [{'file_path': 'a', 'top_chunk_ids': ['A', 'B', 'C', 'D']}]
        self.assertEqual(a.selected_ids(['a'], rows_a, rows_b), {'a': ['A', 'B', 'C']})

    def test_cache_audit_real_case_rejects_changed_input_or_output(self):
        cache = ROOT/'results/reranker_capacity/20261202_fixed500'
        if not (cache/'analysis/independent_audit.json').exists():
            self.skipTest('local audited500 assets unavailable')
        p = a.read(cache/'plan.json')[0]
        old_inp = a.read(cache/p['input_file']); old_feat = a.read(cache/p['feature_file'])
        source = cache/'arms/4B/cases/001.json'; old = a.read(source)
        old_protocol = a.read(cache/'protocol.json')
        inp, feat = copy.deepcopy(old_inp), copy.deepcopy(old_feat)
        inp['partition'] = feat['partition'] = 'development500'
        plan = {'partition': 'development500', 'cache_position': 1}
        result = {**copy.deepcopy(old), 'reused_from500': True,
                  'cache_origin': {'source_position': 1, 'result_path': str(source.resolve()),
                      'result_sha256': a.sha(source), **{k: old[k] for k in
                      ('input_sha256', 'feature_sha256', 'protocol_sha256', 'model_identity_sha256')}}}
        protocol = {'config': {'cache500_run': str(cache), 'arms': {'4B': {
            **old_protocol['config']['arms']['4B'], 'physical_gpu': 1}}},
            'model_files_sha256': old_protocol['model_files_sha256']}
        a.audit_cache(result, inp, feat, plan, '4B', protocol)
        inp['query'] += 'changed'
        with self.assertRaisesRegex(ValueError, 'inference input changed'):
            a.audit_cache(result, inp, feat, plan, '4B', protocol)
        inp['query'] = old_inp['query']
        result['timing']['scoring_seconds'] += 1
        with self.assertRaisesRegex(ValueError, 'Cached output changed: timing'):
            a.audit_cache(result, inp, feat, plan, '4B', protocol)

    def test_cost_excludes_reused_inference(self):
        cases = [fixture(1, True)[-1], fixture(500, False)[-1], fixture(1274, True)[-1]]
        value = a.cost_summary(cases, {'chunk_batch_size': 8, 'joint_batch_size': 4})
        self.assertEqual(value['fresh_remaining1794']['successful_reports'], 1)
        self.assertEqual(value['reused_development500']['reports'], 2)
        self.assertEqual(value['reused_development500']['new_scoring_seconds'], 0.)
        self.assertAlmostEqual(value['new_scoring_seconds'], .12)

    def test_full_synthetic2294_cli_and_incomplete_refusal(self):
        # Immutable-input reconstruction is separately audited against real files.
        # This temp-only fixture exercises 4,588 checkpoints, all output cohorts,
        # timing accounting, primary statistics and rejection of incomplete runs.
        with tempfile.TemporaryDirectory(prefix='full-capacity-analysis-test-') as temporary:
            out = Path(temporary)
            cached_positions = set(range(1, 500)) | {1274}
            fresh_positions = set(range(1, 2295))-cached_positions
            no_overlap = sorted(fresh_positions-{500, 578, 579, 580, 581, 582})
            membership = {'remaining_without_train_dev_query_overlap': {'positions': no_overlap}}
            a.save(out/'cohort_membership.json', membership)
            config = {'arms': {arm: {'model_path': f'models/TEST-{arm}', 'chunk_batch_size': 1,
                                     'joint_batch_size': 1} for arm in a.ARMS}}
            fingerprints = {arm: {'model.safetensors': 'synthetic-'+arm} for arm in a.ARMS}
            a.save(out/'protocol.json', {'config': config, 'model_files_sha256': fingerprints,
                  'cohort_membership_sha256': a.sha(out/'cohort_membership.json')})
            protocol_sha = a.sha(out/'protocol.json')
            model_hashes = {}
            for arm in a.ARMS:
                path = out/'arms'/arm/'model.json'
                a.save(path, {'files_sha256': fingerprints[arm], 'dtype': 'torch.bfloat16',
                              'path': str((ROOT/config['arms'][arm]['model_path']).resolve())})
                model_hashes[arm] = a.sha(path)
            audited = []; cache_success = 0
            for position in range(1, 2295):
                cached = position in cached_positions
                plan, inp, feat, metrics, case = fixture(position, cached, cache_success)
                if cached and inp['status'] == 'ok':
                    cache_success += 1
                audited.append((plan, inp, feat, metrics))
                for arm in a.ARMS:
                    folder = out/'arms'/arm
                    value = {**case, 'arm': arm, 'protocol_sha256': protocol_sha,
                             'model_identity_sha256': model_hashes[arm]}
                    path = folder/'cases'/f'{position:04d}.json'
                    a.save(path, value)
                    a.save(folder/'records'/path.name, {'path': str(path.relative_to(folder)), 'sha256': a.sha(path)})
            args = ['analyze_reranker_capacity_full.py', '--output', str(out), '--repetitions', '10']
            with patch.object(a, 'audit_inputs', return_value=audited), patch.object(a, 'audit_cache'), patch.object(sys, 'argv', args):
                with contextlib.redirect_stdout(io.StringIO()):
                    a.main()
                summary = a.read(out/'analysis/summary.json')
                self.assertEqual(summary['status'], 'completed')
                self.assertEqual(summary['reports'], 2294)
                self.assertEqual(summary['upstream_failures_included'], 1)
                self.assertEqual(summary['cohorts']['remaining1794']['4B_C']['reports'], 1794)
                self.assertEqual(summary['cohorts']['remaining_query_disjoint1788']['8B_C']['reports'], 1788)
                self.assertEqual(summary['cohorts']['historical_project_holdout77']['8B_C']['reports'], 77)
                self.assertEqual(summary['scored_pairs']['4B']['development500'],
                                 {'reports': 500, 'chunks': 68699, 'joint': 4990})
                self.assertEqual(summary['scored_pairs']['8B']['remaining1794']['joint'], 17940)
                self.assertAlmostEqual(summary['cost']['8B']['new_scoring_seconds'], .12*1794)
                stats = a.read(out/'analysis/paired_statistics.json')
                self.assertEqual(stats['multiplicity_family_size'], 2)
                self.assertEqual(stats['contrasts']['8B_vs_4B']['primary']['MAP@10']['delta'], 0.)
                self.assertIn('10次', (out/'analysis/report.md').read_text())
                self.assertEqual(len((out/'analysis/per_report.csv').read_text().splitlines()), 2294*5+1)
                old_hash = a.sha(out/'analysis/summary.json')
                (out/'arms/8B/records/2294.json').unlink()
                with self.assertRaisesRegex(ValueError, 'Experiment incomplete'):
                    a.main()
                self.assertEqual(a.sha(out/'analysis/summary.json'), old_hash)
                with patch.object(sys, 'argv', [*args, '--partial']), contextlib.redirect_stdout(io.StringIO()):
                    a.main()
                partial = a.read(out/'analysis_partial/summary.json')
                self.assertEqual(partial['status'], 'partial')
                self.assertEqual(partial['reports'], 2293)
                self.assertEqual(a.read(out/'analysis_partial/paired_statistics.json')['contrasts'], {})
                self.assertEqual(a.sha(out/'analysis/summary.json'), old_hash)


if __name__ == '__main__':
    unittest.main()
