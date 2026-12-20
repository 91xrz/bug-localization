"""Ensure the public tables keep evaluation cohorts and inference budgets distinct."""
from collections import Counter
import importlib.util
import json
import unittest

from experiments.baselines import replay_recovery as recovery
from hyrer.config import ROOT, read_json
from hyrer.evaluation.tables import METRICS, metric_rows, read_csv, timing_rows


class SupplementTableTests(unittest.TestCase):
    def test_status_matches_public_evidence(self):
        status = read_json(ROOT / 'results/status.json')['supplement']
        files = read_json(ROOT / 'results/provenance.json')['files']
        for group in ('recovery', 'query', 'distillation', 'efficiency'):
            for key, path in status[group].items():
                if key.endswith('source'):
                    self.assertEqual(files[path]['source_commit'], status['source_commit'])
        for r in read_csv(ROOT / status['query']['source']):
            if r['repository'] == 'all' and r['method'].endswith('_ABC'):
                arm = r['method'].removesuffix('_ABC')
                if r['scope'] == 'all':
                    self.assertEqual(int(r['n']), status['query']['reports'])
                    self.assertEqual(int(r['n']) - int(r['failed_by_seed']), status['query']['successful'][arm])
                else:
                    scope = 'common_successful' if r['scope'] == 'common' else r['scope']
                    self.assertEqual(int(r['n']), status['query'][scope])
        distillation = read_json(ROOT / status['distillation']['source'])
        for field in ('settings', 'predictions'):
            self.assertEqual(distillation[field], status['distillation'][field])
        for series, field in [('matched', 'matched_measurements'), ('online', 'online_attempts')]:
            records = read_csv(ROOT / f'results/rq5/{series}-cases.csv')
            self.assertEqual(len(records), status['efficiency'][field])

    def test_recovery_replays_only_failures(self):
        summaries = recovery.check(statistics=importlib.util.find_spec('numpy') is not None)
        status = read_json(ROOT / 'results/status.json')['supplement']['recovery']
        self.assertEqual(sum(row['recovered'] for row in summaries), 731)
        self.assertEqual(sum(row['calls'] for row in summaries), status['additional_calls'])
        for rq, dataset, n in [('rq1', 'swe', 1294), ('rq4', 'ghrb', 134)]:
            rows = [r for r in metric_rows(rq) if r['dataset'] == dataset.upper()
                    and r['repository'] == 'all' and r['scope'] == 'all']
            expected = {r['method']: r for r in summaries if r['dataset'] == dataset}
            self.assertEqual(set(expected), set(status[dataset]['methods']))
            self.assertEqual(sum(r['recovered'] for r in expected.values()), status[dataset]['recovered'])
            self.assertEqual({r['method'] for r in rows if r['view'] == 'post_hoc'}, set(expected))
            for method, result in expected.items():
                for stage, view in [('before', 'primary'), ('after', 'post_hoc')]:
                    row, = [r for r in rows if r['method'] == method and r['view'] == view]
                    self.assertEqual((row['n'], int(row['failed_by_seed'])), (n, result['failed_' + stage]))
                    for key in METRICS:
                        self.assertAlmostEqual(row[key], result[stage + '_' + key], places=12)

    def test_recovery_rejects_modified_evidence(self):
        with (recovery.OUT / 'corrections.jsonl').open() as stream:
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
                         {a+'_'+s for a in ('hypothesis', 'rewrite') for s in ('B', 'AB', 'ABC')})
        grid = [r for r in metric_rows('rq3') if r['experiment'] == 'distillation']
        self.assertEqual({(r['split'], r['n']) for r in grid}, {('validation', 400)})
        self.assertEqual(Counter(r['seed'] for r in grid),
                         {'20261203': 14, '20261204': 14, '20261203/20261204 mean': 14})

    def test_successes_attempts_and_repeats(self):
        times = timing_rows()
        totals = {(r['method'], r['phase']): int(r['n']) for r in times
                  if r['experiment'] == 'online' and r['phase'].startswith('total')}
        self.assertEqual(totals, {('hypothesis', 'total'): 1293, ('rewrite', 'total'): 1292,
                                  ('hypothesis', 'total_all'): 1294, ('rewrite', 'total_all'): 1294})
        matched = [r for r in times if r['experiment'] == 'matched']
        self.assertEqual(len(matched), 12)
        self.assertEqual({(r['n'], r['repeats']) for r in matched}, {('192', '2')})
