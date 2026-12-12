import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import evaluate_b_generator_distilled as e


def record(position, hit=True, failed=False):
    order = [] if failed else ['gold' if hit else 'miss']
    return e.outcome({'position': position}, 'failed' if failed else 'ok', ['gold'], {'Max': order, 'C': order})


def scoring_fixture():
    class Bundle:
        def load(self, path):
            return {'base_files_sha256': {'base': 'sha'}}
    paths = [f'f{i}' for i in range(12)]
    documents = [{'chunk_id': p, 'file_path': p, 'embedding_text': 'source ' + p} for p in paths]
    inp = {'status': 'ok', 'new_order': paths, 'query': 'bug', 'documents': documents,
           'packets': e.canonical_packets(documents)}
    prior = {p: 0. for p in paths}
    chunk = [{'chunk_id': p, 'file_path': p, 'score': float(12 - i), 'input_tokens': 50} for i, p in enumerate(paths)]
    maximum = {c['file_path']: c['score'] for c in chunk}
    packets = {p['file_path']: p for p in inp['packets']}
    joint = [{'file_path': p, 'score': 100. if p == 'f8' else 0., 'input_tokens': 200,
              'packet_sha256': e.packet_digest('bug', packets[p]), 'scoring_mode': 'fresh_joint',
              'source': 'fresh_distilled_0.6B'} for p in paths[:10]]
    head = sorted(paths[:10], key=lambda p: -(.75 * maximum[p] + .25 * (100 if p == 'f8' else 0)))
    value = {'seed': 20261203, 'variant': 'full_distilled', 'status': 'ok', 'bundle_manifest_sha256': 'bundle',
             'input_content_sha256': e.digest(inp), 'prior_content_sha256': e.digest(prior), 'prior': prior,
             'adapter_sha256': {'max': 'max3', 'joint': 'joint3'}, 'model_files_sha256': {'base': 'sha'},
             'chunk_scores': chunk, 'max_scores': maximum, 'joint_scores': joint,
             'orders': {'Max': paths, 'C': head + paths[10:]}, 'joint_counts': {'reused': 0, 'fresh': 10}}
    context = {'config': {'manifest_sha256': 'bundle'}, 'bundle': Bundle(),
               'selected_models': {stage: {str(seed): {'adapter_sha256': f'{stage}{seed % 10}'}
                    for seed in e.SEEDS} for stage in ('max', 'joint')}}
    return value, inp, prior, context


class DistilledEvaluationTests(unittest.TestCase):
    def test_denominator_excludes_failure_keeps_miss_and_pending(self):
        summary = e.summarize([record(1), record(2, hit=False), record(3, failed=True)],
                              [{'position': i} for i in range(1, 5)])
        self.assertEqual((summary['denominator'], summary['excluded_failed_samples'], summary['pending_samples']), (2, 1, 1))
        self.assertEqual(summary['metrics']['C']['Top1'], .5)
        self.assertEqual(summary['status'], 'partial')

    def test_no_success_null_and_pending_record_rejected(self):
        self.assertIsNone(e.summarize([record(1, failed=True)], [{'position': 1}])['metrics']['C'])
        with self.assertRaisesRegex(ValueError, 'pending'):
            e.summarize([{**record(1), 'status': 'pending'}], [{'position': 1}])

    def test_pairing_uses_same_successful_reports(self):
        result = e.paired([record(1), record(2, failed=True), record(3, hit=False)],
                          [record(1, hit=False), record(2), record(3)], {1, 2})
        self.assertEqual(result['positions'], [1])
        self.assertEqual(result['methods']['C']['delta']['MAP@10'], 1)

    def test_seed_mean_uses_both_not_best(self):
        values = {'20261203': e.summarize([record(1)], [{'position': 1}]),
                  '20261204': e.summarize([record(1, hit=False)], [{'position': 1}])}
        self.assertEqual(e.metric_seed_mean(values)['metrics']['C']['Top1'], .5)
        with self.assertRaisesRegex(ValueError, 'Both'):
            e.metric_seed_mean({'20261203': values['20261203']})

    def test_seed_mean_does_not_replace_zero_success_seed(self):
        values = {'20261203': e.summarize([record(1)], [{'position': 1}]),
                  '20261204': e.summarize([record(1, failed=True)], [{'position': 1}])}
        self.assertIsNone(e.metric_seed_mean(values)['metrics']['C'])

    def test_scores_reconstructed_and_head10_boundary_preserved(self):
        value, inp, prior, context = scoring_fixture()
        measured = e.audit_scores(value, inp, prior, ['f8'], 20261203, 'full_distilled', context)
        self.assertEqual(measured['C']['Top1'], 1)
        value['orders']['C'][0], value['orders']['C'][11] = value['orders']['C'][11], value['orders']['C'][0]
        with self.assertRaisesRegex(ValueError, 'top10'):
            e.audit_scores(value, inp, prior, ['f8'], 20261203, 'full_distilled', context)

    def test_cross_seed_adapter_is_rejected(self):
        value, inp, prior, context = scoring_fixture()
        value['adapter_sha256']['joint'] = 'joint4'
        with self.assertRaisesRegex(ValueError, 'same frozen seed'):
            e.audit_scores(value, inp, prior, ['f8'], 20261203, 'full_distilled', context)

    def test_over_budget_chunk_and_cached_distilled_joint_rejected(self):
        value, inp, prior, context = scoring_fixture()
        changed = copy.deepcopy(value)
        changed['chunk_scores'][0]['input_tokens'] = 1537
        with self.assertRaisesRegex(ValueError, 'token budget'):
            e.audit_scores(changed, inp, prior, ['f8'], 20261203, 'full_distilled', context)
        value['joint_scores'][0]['scoring_mode'] = 'cached_original_joint'
        with self.assertRaisesRegex(ValueError, 'fresh student'):
            e.audit_scores(value, inp, prior, ['f8'], 20261203, 'full_distilled', context)

    def test_document_order_uses_old_pool_then_new_ab_additions(self):
        a = [{'file_path': f'f{i}', 'rank': i + 1} for i in range(60)]
        b = list(reversed([{'file_path': r['file_path'], 'rank': 60 - i} for i, r in enumerate(a)]))
        # f10..f19 are absent from old B40+A10 and must follow old-pool members.
        order = [f'f{i}' for i in range(10, 60)]
        inp = {'status': 'ok', 'a_ranking': a, 'b_ranking': b, 'ab_order': order,
               'chunk_ids': {p: [p + '-a', p + '-b'] for p in order}}
        actual = e.expected_document_ids(inp)
        self.assertEqual(actual[-20:], [p + suffix for p in order[:10] for suffix in ('-a', '-b')])
        self.assertEqual(set(actual), {p + s for p in order for s in ('-a', '-b')})


if __name__ == '__main__':
    unittest.main()
