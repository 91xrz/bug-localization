"""Protocol checks for replacing the entire C scorer on frozen candidates."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/experiments'))
from run_reranker_capacity500 import METRICS, max_order, metrics, rank_scores


class RerankerCapacityChecks(unittest.TestCase):
    def setUp(self):
        self.ab = [f'f{i}.py' for i in range(12)]
        self.chunks = [{'chunk_id': f'c{i}', 'file_path': path, 'score': float(i)}
                       for i, path in enumerate(self.ab)]
        self.prior = {path: 0. for path in self.ab}
        self.joint = [{'file_path': path, 'score': 0.} for path in self.ab]

    def test_model_own_max_head_is_refined_and_its_tail_stays_fixed(self):
        # f11 is outside the AB head but enters the freshly scored Max head.
        # Huge priors on the Max tail must never add those files to the head.
        self.prior['f0.py'] = 1e6
        self.prior['f1.py'] = 1e6
        self.joint[2]['score'] = 100.
        orders = rank_scores(self.ab, self.chunks, self.joint, self.prior)
        self.assertEqual(orders['Max'], list(reversed(self.ab)))
        self.assertEqual(orders['ABC'], ['f2.py'] + list(reversed(self.ab[3:])) + ['f1.py', 'f0.py'])
        self.assertEqual(orders['AB'], self.ab)

    def test_top10_only_joint_scores_give_same_ranking_as_all_candidates(self):
        self.joint[2]['score'] = 100.
        self.joint[0]['score'] = 1e9
        full = rank_scores(self.ab, self.chunks, self.joint, self.prior)
        head_only = [row for row in self.joint if row['file_path'] in self.ab[2:]]
        self.assertEqual(rank_scores(self.ab, self.chunks, head_only, self.prior), full)
        with self.assertRaisesRegex(ValueError, 'joint score coverage'):
            rank_scores(self.ab, self.chunks, self.joint[:10], self.prior)

    def test_max_uses_best_chunk_and_breaks_ties_by_ab_rank(self):
        chunks = [{'chunk_id': 'a1', 'file_path': 'a', 'score': -100.},
                  {'chunk_id': 'a2', 'file_path': 'a', 'score': 2.},
                  {'chunk_id': 'b1', 'file_path': 'b', 'score': 2.},
                  {'chunk_id': 'c1', 'file_path': 'c', 'score': 1.9}]
        order, z = max_order(['b', 'a', 'c'], chunks)
        self.assertEqual(order, ['b', 'a', 'c'])
        self.assertEqual(z, {'b': 2., 'a': 2., 'c': 1.9})

    def test_combined_score_ties_follow_max_order_not_ab_order(self):
        chunks = [{'chunk_id': 'a1', 'file_path': 'a', 'score': 1.},
                  {'chunk_id': 'b1', 'file_path': 'b', 'score': 2.},
                  {'chunk_id': 'c1', 'file_path': 'c', 'score': 2.}]
        # Each final score equals zero: .75*z + .25*(-3*z).
        packets = [{'file_path': 'a', 'score': -3.}, {'file_path': 'b', 'score': -6.},
                   {'file_path': 'c', 'score': -6.}]
        result = rank_scores(['a', 'b', 'c'], chunks, packets, {'a': 0., 'b': 0., 'c': 0.})
        self.assertEqual(result['Max'], ['b', 'c', 'a'])
        self.assertEqual(result['ABC'], ['b', 'c', 'a'])

    def test_missing_or_duplicate_chunk_and_joint_scores_are_rejected(self):
        for chunks, joint in [(self.chunks[:-1], self.joint),
                              (self.chunks + self.chunks[:1], self.joint),
                              (self.chunks, self.joint[3:]),
                              (self.chunks, self.joint + self.joint[:1])]:
            with self.subTest(chunks=len(chunks), joint=len(joint)), self.assertRaises(ValueError):
                rank_scores(self.ab, chunks, joint, self.prior)

    def test_invalid_candidate_or_prior_inventory_is_rejected(self):
        for order, prior in [(self.ab + self.ab[:1], self.prior),
                             (self.ab, {k: v for k, v in self.prior.items() if k != 'f0.py'}),
                             (self.ab, {**self.prior, 'unknown.py': 0.})]:
            with self.subTest(order=len(order), prior=len(prior)), self.assertRaises(ValueError):
                rank_scores(order, self.chunks, self.joint, prior)

    def test_nonfinite_values_are_rejected_before_ranking(self):
        for bad in [float('nan'), float('inf'), float('-inf')]:
            for component in ['chunk', 'joint', 'prior']:
                chunks, joint, prior = copy.deepcopy((self.chunks, self.joint, self.prior))
                if component == 'chunk':
                    chunks[0]['score'] = bad
                elif component == 'joint':
                    joint[0]['score'] = bad
                else:
                    prior['f0.py'] = bad
                with self.subTest(value=bad, component=component), self.assertRaises(ValueError):
                    rank_scores(self.ab, chunks, joint, prior)

    def test_failed_report_scores_zero_without_changing_label_denominator(self):
        failed = metrics([], ['missing.py', 'other.py'])
        for field in METRICS.values():
            self.assertEqual(failed[field], 0)
        # A successful report cannot silently discard labels outside its pool.
        successful = metrics(['missing.py', 'irrelevant.py'], ['missing.py', 'other.py'])
        self.assertEqual(successful['average_precision_at_k'], .5)
        self.assertEqual(successful['recall_at_k'], .5)


if __name__ == '__main__':
    unittest.main()
