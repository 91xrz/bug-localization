"""Small, offline regression cases for the saved-score audits."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from frozen500 import outcome, rrl_case, validate_order
from verify_distilled_predictions import FIELDS, verify_case, verify_splits


class ComparisonTests(unittest.TestCase):
    def test_rrl_partition_and_tie_threshold(self):
        self.assertNotEqual(rrl_case(3)[0], rrl_case(4)[0])
        self.assertEqual([rrl_case(n)[1] for n in (1, 3, 4, 500)], [1, 3, 1, 497])
        self.assertEqual([outcome(x, 0) for x in (-2e-12, 1e-12, 2e-12)], ['loss', 'tie', 'win'])

    def test_reject_unmatched_records(self):
        record = dict(dataset_row=1, repository='r', issue_id=2, before_fix_sha='abc', status='ok')
        for invalid in ([], [record, record], [dict(record, issue_id=3)], [dict(record, status='pending')]):
            with self.assertRaises(ValueError):
                validate_order('test', invalid, [record])


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.entry = dict(id='r#1', position=1, dataset_row=0, repository='r', issue_id=1,
                          before_fix_sha='abc', gold=['a', 'absent'], status='ok')
        values = {k: 1 for k in FIELDS}
        values.update({'MAP@10': .5, 'Recall@10': .5})
        self.case = dict(self.entry, prior={'a': 0}, max_scores={'a': 2},
                         chunk_scores=[dict(chunk_id='x', file_path='a', score=2)],
                         joint_scores=[dict(file_path='a', score=0)],
                         orders={'Max': ['a'], 'C': ['a']}, metrics={'Max': values, 'C': values})

    def test_max_source_and_full_gold_denominator(self):
        student = deepcopy(self.case)
        del student['chunk_scores']
        self.assertEqual(verify_case(self.entry, student, self.case)['C']['MAP@10'], .5)
        student['metrics']['C']['MAP@10'] = 1
        with self.assertRaisesRegex(ValueError, 'MAP@10'):
            verify_case(self.entry, student, self.case)

    def test_reject_changed_identity_or_scores(self):
        for updates in (dict(position=2), dict(prior={'a': .3}), dict(joint_scores=self.case['joint_scores'] * 2),
                        dict(orders={'Max': ['a'], 'C': []})):
            with self.assertRaises(ValueError):
                verify_case(self.entry, dict(self.case, **updates), self.case)

    def test_failure_contributes_zero(self):
        entry = dict(self.entry, status='failed')
        zeros = dict.fromkeys(FIELDS, 0)
        case = dict(entry, prior={}, max_scores={}, chunk_scores=[], joint_scores=[],
                    orders={'Max': [], 'C': []}, metrics={'Max': zeros, 'C': zeros})
        self.assertEqual(verify_case(entry, case, case)['C'], zeros)

    def test_reject_shared_group_and_duplicate_rows(self):
        row = dict(dataset_row=1, group_id='g')
        for other in (dict(row, group_id='h'), dict(row, dataset_row=2)):
            with self.assertRaises(ValueError):
                verify_splits({'train': [row], 'test': [other]}, {'train': 1, 'test': 1})
