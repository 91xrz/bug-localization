from collections import Counter
import importlib.util
import json
from statistics import mean
import unittest

from experiments.baselines import replay_recovery as recovery
from hyrer.config import read_json
from hyrer.paths import ROOT
from hyrer.evaluation.protocol import SWEProtocol, score_ranking
from hyrer.evaluation.tables import build_tables, METRICS, metric_rows, read_csv, timing_rows


class EvaluationTests(unittest.TestCase):
    def test_ghrb_keeps_full_denominator_and_rejects_missing_rows(self):
        from hyrer.evaluation.ghrb import summarize_ghrb
        selection = json.loads((ROOT / 'data/splits/ghrb.json').read_text(encoding='utf-8'))
        rows = [dict(r, status='failed') for r in selection['samples']]
        result = summarize_ghrb(rows)
        self.assertEqual((result['reports'], result['failed']), (134, 134))
        self.assertEqual(result['metrics']['MAP@10'], 0.)
        with self.assertRaises(ValueError):
            summarize_ghrb(rows[:-1])

    def test_split_counts_partition_and_no_duplicate_queries(self):
        protocol = SWEProtocol()
        self.assertEqual(protocol.counts, dict(train=600, validation=400, test=1294))
        rows = [r for split in protocol.counts for r in protocol.reports(split)]
        self.assertEqual(sorted(r['position'] for r in rows), list(range(1, 2295)))
        for split in protocol.counts:
            manifest = protocol.selection_manifest(split)
            self.assertEqual([r['position'] for r in manifest['samples']], list(range(1, protocol.counts[split] + 1)))

    def test_all_gold_denominator_and_failure_contract(self):
        self.assertAlmostEqual(score_ranking('ok', ['a', 'c', 'b'], ['a', 'b', 'missing'])['MAP@10'], 5 / 9)
        self.assertTrue(all(v == 0 for v in score_ranking('failed', [], ['a']).values()))
        for status, ranking in [('pending', []), ('failed', ['a'])]:
            with self.assertRaises(ValueError):
                score_ranking(status, ranking, ['a'])

    def test_summary_rejects_missing_duplicate_pending_reports(self):
        protocol = SWEProtocol()
        rows = [dict(r, status='failed') for r in protocol.reports('test')]
        actual = protocol.summarize('test', rows)
        self.assertEqual(actual['failed'], 1294)
        self.assertEqual(actual['metrics']['MAP@10'], 0)
        for values in [rows[:-1], rows[:-1] + [rows[0]], [dict(rows[0], status='pending')] + rows[1:]]:
            with self.assertRaises(ValueError):
                protocol.summarize('test', values)

    def test_public_single_seed_metrics_recompute_from_report_rows(self):
        definition = json.loads((ROOT / 'configs/checkpoint.json').read_text(encoding='utf-8'))
        for split in ('test', 'validation'):
            rows = read_csv(ROOT / f'results/rq2/loss-{split}-cases.csv')
            self.assertEqual(len(rows), definition['results'][split]['reports'])
            expected = {r['dataset_row'] for r in SWEProtocol().reports(split)}
            self.assertEqual({int(r['dataset_row']) for r in rows}, expected)
            for metric in METRICS:
                value = mean(float(r['E5_20261203_' + metric]) for r in rows)
                self.assertAlmostEqual(value, definition['results'][split]['metrics'][metric], places=12)

    def test_locagent_verified_scope_scores_and_failures(self):
        report = json.loads((ROOT / 'results/rq1/locagent-test1294.json').read_text(encoding='utf-8'))
        receipt = json.loads((ROOT / 'results/rq1/locagent-verification.json').read_text(encoding='utf-8'))
        rows = read_csv(ROOT / 'results/rq1/locagent-test-cases.csv')
        self.assertEqual((receipt['status'], receipt['scope'], receipt['full_run_audited']),
                         ('passed', 'frozen_test1294', False))
        self.assertEqual(len(rows), 1294)
        self.assertEqual(sum(r['status'] == 'failed' for r in rows), 448)
        self.assertEqual({int(r['dataset_row']) for r in rows}, {r['dataset_row'] for r in SWEProtocol().reports('test')})
        for metric in METRICS:
            self.assertAlmostEqual(mean(float(r[metric]) for r in rows), report['metrics'][metric], places=12)
            self.assertTrue(all(float(r[metric]) == 0 for r in rows if r['status'] == 'failed'))

    def test_generated_tables_match_versioned_evidence(self):
        result = build_tables(check=True)
        self.assertGreater(result['table_rows'], 0)

    def test_recovery_replays_only_failures(self):
        summaries = recovery.check(statistics=importlib.util.find_spec('numpy') is not None)
        self.assertEqual(sum(row['recovered'] for row in summaries), 731)
        self.assertEqual(sum(row['calls'] for row in summaries), 2203)
        expected_methods = {
            'swe': {'LocAgent', 'Agentless', 'RRL', 'CoSIL'},
            'ghrb': {'Agentless', 'CoSIL', 'RRL'},
        }
        expected_recovered = {'swe': 626, 'ghrb': 105}
        for rq, dataset, n in [('rq1', 'swe', 1294), ('rq4', 'ghrb', 134)]:
            rows = [r for r in metric_rows(rq) if r['dataset'] == dataset.upper()
                    and r['repository'] == 'all' and r['scope'] == 'all']
            expected = {r['method']: r for r in summaries if r['dataset'] == dataset}
            self.assertEqual(set(expected), expected_methods[dataset])
            self.assertEqual(sum(r['recovered'] for r in expected.values()), expected_recovered[dataset])
            self.assertEqual({r['method'] for r in rows if r['view'] == 'post_hoc'}, set(expected))
            for method, result in expected.items():
                for stage, view in [('before', 'primary'), ('after', 'post_hoc')]:
                    row, = [r for r in rows if r['method'] == method and r['view'] == view]
                    self.assertEqual((row['n'], int(row['failed_by_seed'])), (n, result['failed_' + stage]))
                    for key in METRICS:
                        self.assertAlmostEqual(row[key], result[stage + '_' + key], places=12)

    def test_recovery_rejects_modified_evidence(self):
        with (recovery.OUT / 'corrections.jsonl').open(encoding='utf-8') as stream:
            first = json.loads(next(stream))
        for edit in [dict(previous='ok'), dict(hit_ranks=[0]), dict(ranking=['same.py', 'same.py']),
                     dict(status='pending'), dict(gold_count=0), dict(metrics={})]:
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                recovery.validate_patch(dict(first, **edit), 'locagent')
        original, before, _ = recovery.original('swe')
        with self.assertRaisesRegex(ValueError, 'Missing or extra'):
            recovery.apply('swe-locagent', original, before, [first])

    def test_recovery_preserves_original_ghrb_intersection(self):
        for source, expected in [(recovery.TABLES['ghrb'], 75), (recovery.OUT / 'ghrb-cases.csv', 132)]:
            common = [r for r in read_csv(source) if all(r[k + '_failed'] == '0' for k in recovery.EXTERNAL)]
            self.assertEqual(len(common), expected)
        rows = [r for r in metric_rows('rq4') if r['scope'] == 'common' and r['repository'] == 'all']
        self.assertEqual({(r['n'], r['view']) for r in rows}, {(75, 'primary')})

    def test_query_scopes_and_distillation_split(self):
        query = [r for r in metric_rows('rq2') if r['experiment'] == 'query' and r['repository'] == 'all']
        self.assertEqual(Counter((r['scope'], r['n']) for r in query),
                         {('all', 1294): 8, ('common', 1292): 8, ('similar_length', 146): 8})
        self.assertEqual({r['method'] for r in query if r['view'] == 'primary'},
                         {a + '_' + s for a in ('hypothesis', 'rewrite') for s in ('B', 'AB', 'ABC')})
        grid = [r for r in metric_rows('rq3') if r['experiment'] == 'distillation']
        self.assertEqual({(r['split'], r['n']) for r in grid}, {('validation', 400)})
        self.assertEqual(Counter(r['seed'] for r in grid),
                         {'20261203': 14, '20261204': 14, '20261203/20261204 mean': 14})
        distillation = read_json(ROOT / 'results/rq3/sensitivity-audit.json')
        self.assertEqual((distillation['settings'], distillation['predictions']), (14, 11200))

    def test_timing_tables_cover_training_online_and_matched(self):
        times = timing_rows()
        self.assertEqual({r['experiment'] for r in times}, {'training', 'online', 'matched'})
        totals = {(r['method'], r['phase']): int(r['n']) for r in times
                  if r['experiment'] == 'online' and r['phase'].startswith('total')}
        self.assertEqual(totals, {('hypothesis', 'total'): 1293, ('rewrite', 'total'): 1292,
                                  ('hypothesis', 'total_all'): 1294, ('rewrite', 'total_all'): 1294})
        matched = [r for r in times if r['experiment'] == 'matched']
        self.assertEqual(len(matched), 12)
        self.assertEqual({(r['n'], r['repeats']) for r in matched}, {('192', '2')})
        self.assertEqual(len(read_csv(ROOT / 'results/rq5/online-cases.csv')), 2588)
        self.assertEqual(len(read_csv(ROOT / 'results/rq5/matched-cases.csv')), 1536)
