"""Test-only verification tolerates roundoff while preserving evidence and scope."""
import copy
import csv
import importlib.util
from pathlib import Path
from statistics import mean
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
SPEC = importlib.util.spec_from_file_location('locagent_test_verification', ROOT / 'scripts/analysis/verify_locagent_test.py')
check = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(check)


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        self.expected = [{'instance_id': 'django__django-14802', 'status': 'ok',
                          'ranked_files': ['a.py', 'b.py'], 'average_precision': 0.7305555555555555, 'hit_at_1': 1}]

    def test_nested_roundoff_passes_without_weakening_discrete_checks(self):
        actual = copy.deepcopy(self.expected)
        actual[0]['average_precision'] = 0.7305555555555556
        with self.assertRaises(ValueError):
            check.original.compare_values(actual, self.expected, 'evaluation')
        check.compare_values(actual, self.expected, 'evaluation')

    def test_changed_metrics_ranking_and_identity_fail(self):
        for key, value in [('average_precision', .73056), ('average_precision', float('nan')),
                           ('average_precision', float('inf')), ('average_precision', True),
                           ('hit_at_1', 1.000000000001), ('hit_at_1', True),
                           ('instance_id', 'other'), ('status', 'failed'), ('ranked_files', ['b.py', 'a.py'])]:
            actual = copy.deepcopy(self.expected)
            actual[0][key] = value
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, r'evaluation\[0\]'):
                check.compare_values(actual, self.expected, 'evaluation')

    def test_missing_or_extra_reports_fail(self):
        for actual in ([], self.expected * 2, tuple(self.expected)):
            with self.assertRaises(ValueError):
                check.compare_values(actual, self.expected, 'evaluation')

    def test_cutoff_and_failure_zeroes_preserve_all_gold(self):
        predictions = [dict(instance_id='ok', status='ok', ranked_files=[f'{i}.py' for i in range(12)]),
                       dict(instance_id='failed', status='failed', ranked_files=['target.py'])]
        gold = [dict(instance_id='ok', gold_files=['0.py', '10.py', 'missing.py']),
                dict(instance_id='failed', gold_files=['target.py'])]
        scores = check.score_test(predictions, gold)
        self.assertEqual(scores[0]['average_precision_at_k'], 1/3)
        self.assertEqual(scores[0]['recall_at_k'], 1/3)
        self.assertEqual(scores[1]['average_precision_at_k'], 0.)
        self.assertEqual(scores[1]['top_1'], 0)


class PublishedTestResults(unittest.TestCase):
    def test_only_frozen_test_reports_and_consistent_metrics(self):
        folder = ROOT / 'docs/locagent'
        receipt = check.original.read_json(folder / 'verification.json')
        summary = check.original.read_json(folder / 'test1294.json')
        self.assertEqual(receipt['status'], 'passed')
        self.assertEqual(receipt['scope'], 'frozen_test1294')
        self.assertIs(receipt['full_run_audited'], False)
        for name, checksum in receipt['files'].items():
            self.assertEqual(check.original.sha256(folder / name), checksum)
        with (folder / 'test-cases.csv').open() as stream:
            rows = list(csv.DictReader(stream))
        selected = check.SWEProtocol().reports('test')
        self.assertEqual(len(rows), 1294)
        self.assertEqual(set(receipt['cases']), {str(r['position']) for r in selected})
        for row, meta in zip(rows, selected, strict=True):
            for key in meta:
                self.assertEqual(row[key], str(meta[key]))
            if row['status'] == 'failed':
                self.assertTrue(all(float(row[k]) == 0 for k in check.FIELDS))
        self.assertEqual(sum(r['status'] == 'failed' for r in rows), summary['failed'])
        for metric, value in summary['metrics'].items():
            self.assertAlmostEqual(mean(float(r[metric]) for r in rows), value, places=12)


if __name__ == '__main__':
    unittest.main()
