from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
import evaluate_b_generator_retrieval as e


def case(position, b, ab, failed=False):
    return e.outcome({'position': position}, 'failed' if failed else 'ok', ['gold'], {'B': b, 'AB': ab})


class RetrievalEvaluationTests(unittest.TestCase):
    def test_stage_metrics_independent_and_failed_excluded(self):
        rows = [case(1, ['miss'], ['gold']), case(2, ['gold'], ['miss']), case(3, [], [], True)]
        result = e.summarize(rows, [{'position': i} for i in range(1, 5)])
        self.assertEqual((result['denominator'], result['excluded_failed_samples'], result['pending_samples']), (2, 1, 1))
        self.assertEqual(result['metrics']['B']['Top1'], .5)
        self.assertEqual(result['metrics']['AB']['Top1'], .5)
        self.assertEqual(result['status'], 'partial')

    def test_common_success_pairing_does_not_include_failure_or_pending(self):
        left = [case(1, ['gold'], ['miss']), case(2, [], [], True), case(3, ['miss'], ['gold'])]
        right = [case(1, ['miss'], ['gold']), case(2, ['gold'], ['gold']), case(3, ['gold'], ['miss'])]
        result = e.paired(left, right, {1, 2})
        self.assertEqual(result['positions'], [1])
        self.assertEqual(result['methods']['B']['delta']['Top1'], 1)
        self.assertEqual(result['methods']['AB']['delta']['Top1'], -1)

    def test_zero_success_metrics_null_and_nonterminal_rejected(self):
        row = case(1, [], [], True)
        self.assertIsNone(e.summarize([row], [{'position': 1}])['metrics']['B'])
        with self.assertRaisesRegex(ValueError, 'pending'):
            e.summarize([{**row, 'status': 'pending'}], [{'position': 1}])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            e.summarize([row, row], [{'position': 1}, {'position': 2}])

    def test_success_cannot_have_empty_ranking_and_failure_cannot_keep_one(self):
        with self.assertRaises(ValueError):
            case(1, [], ['gold'])
        with self.assertRaises(ValueError):
            case(1, ['gold'], [], True)


if __name__ == '__main__':
    unittest.main()
