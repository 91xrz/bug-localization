"""Audit and aggregation behavior for the full-cohort extension."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts/analysis'), str(ROOT / 'src')]
import analyze_max_margin_full as analysis
from bug_localization.evidence_packets import file_packets


def row(position, status='ok'):
    paths = [f'f{i}.py' for i in range(12)] if status == 'ok' else []
    return {'id': f'repo#{position}@before', 'position': position, 'dataset_row': position - 1,
            'repository': 'repo', 'issue_id': position, 'before_fix_sha': 'before',
            'status': status, 'hard': False, 'gold': ['f10.py', 'unretrieved.py'],
            'paths': paths, 'prior': dict.fromkeys(paths, 0.), 'input_sha256': 'frozen-input'}


def case_fixture(position=1, status='ok'):
    r = row(position, status)
    inp = {key: r[key] for key in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha', 'status')}
    docs = [{'chunk_id': f'c{i}', 'file_path': path, 'embedding_text': f'code {i}'}
            for i, path in enumerate(r['paths'])]
    inp.update(query='report', documents=docs, packets=file_packets(docs))
    chunks = [{'chunk_id': d['chunk_id'], 'file_path': d['file_path'], 'score': float(i)}
              for i, d in enumerate(docs)]
    maximum = list(reversed(r['paths']))
    final = ['f10.py', 'f11.py'] + maximum[2:] if maximum else []
    hashes = analysis.packet_digests(inp) if maximum else {}
    joint = [{'file_path': p, 'score': 10. if p == 'f10.py' else 0., 'packet_sha256': hashes[p]}
             for p in maximum[:10]]
    c = {key: r[key] for key in analysis.IDENTITY}
    c.update(row_sha256=analysis.digest(r), input_sha256=r['input_sha256'], manifest_sha256='manifest',
             prior=r['prior'], chunk_scores=chunks, joint_scores=joint,
             max_scores={v['file_path']: v['score'] for v in chunks},
             orders={'Max': maximum, 'C': final},
             metrics={'Max': analysis.metrics(maximum, r['gold']), 'C': analysis.metrics(final, r['gold'])})
    return r, inp, c


def record(position, baseline, first, second, split='test', status='ok'):
    labels = ['g.py']
    models = {}
    for name, correct in [('base', baseline), ('seed1', first), ('seed2', second)]:
        order = ['g.py', 'n.py'] if correct else ['n.py', 'g.py']
        if status != 'ok':
            order = []
        models[name] = {'metrics': {s: analysis.metrics(order, labels) for s in analysis.STAGES},
                        # This deliberately disagrees with fresh base outcomes.
                        'baseline_metrics': {s: {'Top1': 1 - int(baseline)} for s in analysis.STAGES}}
    return {'id': str(position), 'position': position, 'split': split, 'status': status,
            'repository': 'repo', 'hard': False, 'models': models}


class FullMaxAnalysisTests(unittest.TestCase):
    def test_exact_split_counts_and_identity_disjointness(self):
        splits = dict(zip(analysis.SPLITS, [[row(1)], [row(2)], [row(3)]]))
        expected = dict.fromkeys(analysis.SPLITS, 1)
        self.assertEqual(analysis.validate_splits(splits, expected), {'all': 3, **expected})
        duplicate = copy.deepcopy(splits)
        duplicate['test'][0]['dataset_row'] = 0
        with self.assertRaisesRegex(ValueError, 'overlapping report dataset_row'):
            analysis.validate_splits(duplicate, expected)
        duplicate = copy.deepcopy(splits)
        duplicate['test'][0]['issue_id'] = 1
        with self.assertRaisesRegex(ValueError, 'overlapping report identity'):
            analysis.validate_splits(duplicate, expected)
        with self.assertRaisesRegex(ValueError, 'Incorrect report count'):
            analysis.validate_splits(splits, {**expected, 'test': 2})

    def test_duplicate_groups_must_stay_in_same_split(self):
        splits = dict(zip(analysis.SPLITS, [[row(1)], [row(2)], [row(3)]]))
        splits['train'][0]['group_id'] = 'same-report-text'
        splits['test'][0]['group_id'] = 'same-report-text'
        with self.assertRaisesRegex(ValueError, 'group crosses splits'):
            analysis.validate_splits(splits, dict.fromkeys(analysis.SPLITS, 1))

    def test_model_fingerprint_and_configuration_must_match_across_splits(self):
        rows = dict(zip(analysis.SPLITS, [[row(1)], [row(2)], [row(3)]]))
        common = {'config_sha256': 'config', 'evaluator_sha256': 'evaluator', 'scorer_sha256': 'scorer',
                  'formula': '.75z+.25u+4p', 'head': 10, 'chunk_max_tokens': 1536, 'joint_max_tokens': 4096}
        manifests = {m: {s: {**common, 'student_sha256': m, 'rows_sha256': analysis.digest(rs)}
                         for s, rs in rows.items()} for m in ('base', 'seed1', 'seed2')}
        fingerprints, _ = analysis.validate_manifests(manifests, rows)
        self.assertEqual(fingerprints, dict(zip(manifests, manifests)))
        invalid = copy.deepcopy(manifests)
        invalid['seed1']['train']['student_sha256'] = 'different-model'
        with self.assertRaisesRegex(ValueError, 'fingerprint changed'):
            analysis.validate_manifests(invalid, rows)
        invalid = copy.deepcopy(manifests)
        invalid['seed1']['train']['config_sha256'] = 'different-config'
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            analysis.validate_manifests(invalid, rows)
        with self.assertRaisesRegex(ValueError, 'Locked model fingerprint'):
            analysis.validate_manifests(manifests, rows, {**fingerprints, 'seed1': 'wrong'})

    def test_independent_score_reconstruction_preserves_head_tail_and_all_gold_denominator(self):
        r, inp, c = case_fixture()
        result = analysis.audit_case(c, r, inp, 'manifest')
        self.assertEqual(result['orders']['Max'][0], 'f11.py')
        self.assertEqual(result['orders']['C'][0], 'f10.py')
        self.assertEqual(result['metrics']['C']['MAP@10'], .5)  # One unretrieved gold remains in denominator.
        self.assertEqual(result['orders']['C'][10:], result['orders']['Max'][10:])
        bad = copy.deepcopy(c)
        bad['orders']['C'][10:] = list(reversed(bad['orders']['C'][10:]))
        with self.assertRaisesRegex(ValueError, 'ranking differs'):
            analysis.audit_case(bad, r, inp, 'manifest')

    def test_score_inventory_packet_hash_and_case_provenance_are_audited(self):
        r, inp, c = case_fixture()
        for change, text in [
                (lambda x: x['chunk_scores'].pop(), 'inventory differs'),
                (lambda x: x['joint_scores'][0].update(packet_sha256='wrong'), 'packet checksum'),
                (lambda x: x.update(manifest_sha256='wrong'), 'manifest checksum'),
                (lambda x: x['max_scores'].update({'f11.py': 100.}), 'Max scores differ')]:
            bad = copy.deepcopy(c)
            change(bad)
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, text):
                analysis.audit_case(bad, r, inp, 'manifest')

    def test_failure_is_zero_and_cannot_gain_synthetic_scores(self):
        r, inp, c = case_fixture(status='failed')
        values = analysis.audit_case(c, r, inp, 'manifest')['metrics']
        self.assertTrue(all(v == 0 for stage in values.values() for v in stage.values()))
        c['joint_scores'] = [{'file_path': 'f10.py', 'score': 100.}]
        with self.assertRaisesRegex(ValueError, 'Failed report has model scores'):
            analysis.audit_case(c, r, inp, 'manifest')

    def test_paired_transitions_use_fresh_base_and_ignore_historical_baseline_fields(self):
        records = [record(1, True, False, True), record(2, False, True, False)]
        result = analysis.cohort_summary(records, ['base', 'seed1', 'seed2'])
        paired = result['paired_vs_fresh_base']['seed1']['C']
        self.assertEqual(paired['corrected_ids'], ['2'])
        self.assertEqual(paired['regressed_ids'], ['1'])
        self.assertEqual(paired['net'], 0)

    def test_report_weighted_aggregation_is_not_an_average_of_split_means(self):
        records = [record(i, False, True, True, 'train') for i in range(3)]
        records += [record(3, False, False, False, 'validation')]
        records += [record(i, False, False, False, 'test') for i in range(4, 6)]
        result = analysis.cohort_summary(records, ['base', 'seed1', 'seed2'])
        self.assertEqual(result['models']['seed_mean']['methods']['C']['Top1'], .5)
        self.assertNotEqual(result['models']['seed_mean']['methods']['C']['Top1'], 1 / 3)

    def test_failure_denominator_and_seed_mean_are_retained_without_ensembling(self):
        records = [record(1, False, True, False), record(2, False, True, True, status='failed')]
        result = analysis.cohort_summary(records, ['base', 'seed1', 'seed2'])
        self.assertEqual(result['reports'], 2)
        self.assertEqual(result['upstream_failed'], 1)
        self.assertEqual(result['models']['seed1']['methods']['C']['Top1'], .5)
        self.assertEqual(result['models']['seed2']['methods']['C']['Top1'], 0.)
        self.assertEqual(result['models']['seed_mean']['methods']['C']['Top1'], .25)
        self.assertEqual(result['models']['seed_mean']['top1_hits']['C'], .5)

    def test_overlapping_file_joint_scores_cannot_change_between_model_arms(self):
        seen = {}
        self.assertEqual(analysis.verify_shared_joint(seen, [{'file_path': 'a', 'score': 1.}]), 0)
        self.assertEqual(analysis.verify_shared_joint(seen, [{'file_path': 'a', 'score': 1.},
                                                            {'file_path': 'new', 'score': 2.}]), 1)
        with self.assertRaisesRegex(ValueError, 'Joint score changed across'):
            analysis.verify_shared_joint(seen, [{'file_path': 'a', 'score': 1.1}])


if __name__ == '__main__':
    unittest.main()
