"""Test Java trace verification and cost attribution without a checkpoint or a dataset."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts/analysis'))

import audit_locagent_ghrb as java
import report_external_top10 as report


def fixture(repaired=False):
    files = [f'src/A{i}.java' for i in range(10)]
    event = dict(step=1, status='ok', name='search_code_snippets', observed=files[3:9], abbreviated=False)
    samples = [dict(index=i, steps=2, repairs=0, failure='', parse_errors=0, tools=[event] if i == 0 else [],
                    first=[files[0], files[1+i]], files=[files[0], files[1+i]]) for i in range(2)]
    if repaired:
        samples[1].update(first=[], repairs=1, failure='no_valid_file')

    def stats(n):
        return dict(calls=n, prompt_tokens=20*n, completion_tokens=8*n)

    return dict(report=dict(position=1, dataset_row=0, repository='org/repo', issue_id='id', before_fix_sha='commit'),
                samples=samples, graph=dict(nodes=dict(file=10, directory=1), edges=dict(contains=10),
                                            syntax_error_files=0), source_files=12, status='ok',
                original=None if repaired else files[:3], recovered=files[:3],
                continued=files[:3] + files[:2:-1], ranking=files, gold_count=3, eligible_gold=2,
                hits=dict(original=[] if repaired else [2], recovered=[2], continued=[2, 4], ranking=[2, 10]),
                usage=dict(steps=stats(4), repairs=stats(int(repaired)), extensions=stats(2)),
                prediction_sha256='a'*64, inputs_sha256='b'*64, candidates_sha256='c'*64)


class ReportTest(unittest.TestCase):
    def test_rejects_missing_and_repeated_reports(self):
        line = json.dumps(fixture()) + '\n'
        with self.assertRaisesRegex(ValueError, 'Missing'):
            java.checked_records(line)
        with self.assertRaisesRegex(ValueError, 'order'):
            java.checked_records(line * 2)

    def test_rejects_changed_fusion_continuation_and_evidence(self):
        for stage in ['original', 'recovered', 'continued', 'ranking']:
            with self.subTest(stage=stage):
                record = fixture()
                record[stage].reverse()
                with self.assertRaises(ValueError):
                    java.verify_record(record)
        record = fixture()
        record['samples'][0]['tools'][0]['observed'].reverse()
        with self.assertRaisesRegex(ValueError, 'ordering'):
            java.verify_record(record)

    def test_rejects_same_file_scored_differently(self):
        record = fixture()
        record['hits']['continued'] = [2, 5]
        with self.assertRaisesRegex(ValueError, 'inconsistent'):
            java.verify_record(record)

    def test_cannot_repair_success_or_count_empty_trajectory(self):
        record = fixture()
        record['samples'][0].update(repairs=1)
        with self.assertRaisesRegex(ValueError, 'repair'):
            java.verify_record(record)
        record = fixture(repaired=True)
        record['samples'][1]['files'] = []
        with self.assertRaisesRegex(ValueError, 'fusion'):
            java.verify_record(record)

    def test_ledger_and_all_gold_denominator(self):
        data = fixture(repaired=True)
        java.verify_record(data)
        row, = java.case_rows({1: data})
        self.assertEqual((row['from_tools'], row['from_extension']), (6, 1))
        self.assertEqual(row['calls'], 7)
        self.assertAlmostEqual(row['ranking_AP10'], (.5 + .2)/3)

    @patch.dict(report.NAMES, {'ghrb': 1})
    @patch.object(report, 'METHODS', ['LocAgent'])
    def test_cost_metadata_never_affects_rank_checks(self):
        for repair in [False, True]:
            proof = fixture(repair)
            ref = {k: str(v) for k, v in proof['report'].items()}
            row = dict(ref, dataset='ghrb', method='LocAgent', seed='42', gold_count='3')
            for view in report.VIEWS:
                key = {'expanded': 'recovered', 'original': 'original', 'recovered': 'recovered',
                       'distinct10': 'continued'}.get(view, 'ranking')
                row[view + '_len'] = str(len(proof[key])) if proof[key] is not None else '-1'
                row[view + '_hits'] = ' '.join(map(str, proof['hits'][key]))

            def verify():
                return next(report.check_inputs('ghrb', iter([row]), iter([]), [ref], [ref], {1: proof}))[3]

            scores = verify()
            self.assertEqual(scores['original']['calls'], 4)
            self.assertEqual(scores['original']['failed'], int(repair))
            self.assertEqual(scores['expanded']['calls'], 4 + int(repair))
            self.assertEqual(scores['distinct10']['calls'], 6 + int(repair))
            self.assertEqual(scores['distinct10']['extra_calls'], 2)
            self.assertAlmostEqual(scores['native10']['MAP@10'], (.5 + .2)/3)
            row['native10_hits'] = '2 4'
            with self.assertRaisesRegex(ValueError, 'not supported'):
                verify()


if __name__ == '__main__':
    unittest.main()
