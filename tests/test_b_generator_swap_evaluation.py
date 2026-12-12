import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
spec = importlib.util.spec_from_file_location('swap_eval_tests', ROOT / 'scripts/analysis/evaluate_b_generator_swap.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def outcome(position, ranking=None, failed=False):
    ranking = [] if failed else (ranking if ranking is not None else ['a'])
    return {'position': position, 'dataset_row': position - 1, 'status': 'failed' if failed else 'ok',
            'rankings': {stage: ranking for stage in module.STAGES},
            'metrics_by_method': {stage: module.independent_metrics(ranking, ['a']) for stage in module.STAGES},
            'error': 'generation failed' if failed else None}


class GeneratorSwapEvaluationTests(unittest.TestCase):
    def test_failed_excluded_and_valid_miss_retained_with_pending(self):
        expected = [{'position': p} for p in range(1, 5)]
        report = module.model_summary([outcome(1), outcome(2, ['wrong']), outcome(3, failed=True)], expected)
        self.assertEqual((report['denominator'], report['excluded_failed_samples'], report['pending_samples']), (2, 1, 1))
        self.assertEqual(report['status'], 'partial')
        self.assertEqual(report['attempted_samples'], 3)
        self.assertEqual(report['metrics_by_method']['ABC']['MAP@10'], .5)

    def test_empty_success_is_null_and_duplicate_rows_rejected(self):
        report = module.model_summary([outcome(1, failed=True)], [{'position': 1}])
        self.assertIsNone(report['metrics_by_method']['B'])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            module.model_summary([outcome(1), outcome(1)], [{'position': 1}, {'position': 2}])

    def test_pending_outcome_cannot_fake_completion(self):
        with self.assertRaisesRegex(ValueError, 'Nonterminal'):
            module.model_summary([{**outcome(1), 'status': 'pending'}], [{'position': 1}])

    def test_paired_comparison_only_uses_common_successes(self):
        left = [outcome(1), outcome(2, failed=True), outcome(3, ['wrong'])]
        right = [outcome(1, ['wrong']), outcome(2), outcome(3)]
        result = module.paired(left, right)
        self.assertEqual(result['positions'], [1, 3])
        self.assertEqual(result['methods']['ABC']['AP_wins'], 1)
        self.assertEqual(result['methods']['ABC']['AP_losses'], 1)
        self.assertEqual(result['methods']['ABC']['delta']['MAP@10'], 0)
        restricted = module.paired(left, right, {3})
        self.assertEqual(restricted['positions'], [3])
        self.assertEqual(restricted['methods']['B']['delta']['MAP@10'], -1)

    def test_raw_reconstruction_changes_only_head_and_preserves_exact_ties(self):
        base = [f'f{i}' for i in range(12)]
        row = {'status': 'ok', 'base': base, 'z': [0.] * 10, 'u': [0.] * 10, 'p': [0.] * 10}
        row['p'][8] = 1
        order = module.raw_ranking(row)
        self.assertEqual(order, ['f8', *base[:8], 'f9', 'f10', 'f11'])
        self.assertEqual(order[10:], base[10:])
        self.assertEqual(set(order[:10]), set(base[:10]))

    def test_metrics_at5_do_not_include_rank6_hit(self):
        values = module.independent_metrics(['b', 'c', 'd', 'e', 'f', 'a'], ['a'])
        self.assertEqual(values['MAP@5'], 0)
        self.assertAlmostEqual(values['MAP@10'], 1 / 6)

    def test_checkpoint_tamper_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'case.json'
            module.save(path, outcome(1))
            module.checked(path)
            path.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                module.checked(path)

    def test_native_qwen_tokens_must_equal_historical_ids(self):
        class Tokenizer:
            def apply_chat_template(self, *args, tokenize=False, **kwargs):
                return [1, 2] if tokenize else 'rendered'
            def __call__(self, *args, **kwargs):
                return {'input_ids': [1, 1, 2]}
        identity = {'max_input_tokens': 16384, 'max_new_tokens': 1024}
        sample = {'position': 1}
        payload = {'original_report': 'bug'}
        saved = {'sample': sample, 'identity': identity, 'payload': payload,
                 'key': module.digest({'identity': identity, 'payload': payload})}
        with self.assertRaisesRegex(ValueError, 'input token IDs'):
            module.verify_generation(saved, sample, 'bug', identity, Tokenizer())


if __name__ == '__main__':
    unittest.main()
