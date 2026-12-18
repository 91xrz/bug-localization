"""Checks for the SWE A/B test replay that do not require the local result caches."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.analysis.ab_complementarity import summarize
from scripts.analysis.analyze_ab_test import method_rows, paired
from scripts.analysis import replay_ab_test as replay


class ReplayTest(unittest.TestCase):
    def test_rebuild_checks_file_maxima_against_complete_ranking(self):
        meta = dict(position=3)
        gold = ['x']
        data = dict(**meta, status='ok', candidate_fingerprint='files', ground_truth=gold, assets='snapshot',
                    file_aggregation='max',
                    chunk_scores=[dict(file_path=p, chunk_id=str(i), cosine_similarity=s)
                                  for i, (p, s) in enumerate([('a', .25), ('b', .5), ('a', .75)])],
                    ranking=[dict(file_path='a', rank=1, score=1.75), dict(file_path='b', rank=2, score=1.5)])
        with TemporaryDirectory() as tmp, patch.object(replay, 'REF', Path(tmp)):
            path = Path(tmp) / 'case.json'
            path.write_text(json.dumps(data))
            record = dict(result_file=path.name, result_sha256=replay.sha(path), assets='snapshot',
                          candidate_fingerprint='files', ground_truth=gold)
            self.assertEqual(replay.rebuild(record, meta, gold), data['ranking'])
            data['chunk_scores'][2]['cosine_similarity'] = 0.
            path.write_text(json.dumps(data))
            record['result_sha256'] = replay.sha(path)
            with self.assertRaisesRegex(ValueError, 'Max replay mismatch'):
                replay.rebuild(record, meta, gold)

    def test_independent_status_on_failed_hypothesis(self):
        case = dict(position=1274, dataset_row=1273, repository='r', issue_id=1, before_fix_sha='s',
                    query_sha256='q', status='failed', gold=['x'], rankings=dict(A=['x'], A_filtered=['x'],
                    L0=['x'], AB=[], ABC=[], B=[], H0=[]))
        for name in case['rankings']:
            row, = method_rows([case], name, replay.INDEPENDENT)
            self.assertEqual(row['status'], 'ok' if name in ('L0', 'A', 'A_filtered') else 'failed')

    def test_same_eligibility_on_both_sides(self):
        case = dict(position=2, status='ok', gold=['x'], rankings=dict(A=['tests/y.py'], A_filtered=['x'], B=['x']))
        summary, _ = summarize([case], 'matched')
        self.assertEqual(summary['paired_hits']['both'], 1)
        self.assertEqual(summary['overlap_mean_paired'], 1)
        case['rankings']['A_filtered'] = ['tests/y.py']
        with self.assertRaises(ValueError):
            summarize([case], 'matched')

    def test_pair_order_and_holm_family(self):
        plan = dict(seed=4, repetitions=200, contrasts=[['B', 'A'], ['AB', 'B']])
        tests = paired(dict(A=[0.] * 10, B=[1.] * 10, AB=[1.] * 10), ['r'] * 10, plan)
        self.assertEqual(tests['B-A']['wins'], 10)
        self.assertEqual(tests['B-A']['p_holm'], 2 * tests['B-A']['p_two_sided_paired_randomization'])
        self.assertEqual(tests['AB-B']['p_holm'], 1.)
