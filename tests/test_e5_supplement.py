"""Offline consistency checks for the published E5 supplement, without GPU or local results."""
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from statistics import fmean
import sys
import unittest
from unittest.mock import patch
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'scripts/experiments'), str(ROOT/'scripts/analysis')]
from bug_localization.swe_protocol import SWEProtocol
from e5_supplement import component_order
from score_e5_views import compute, rerank
from analyze_e5_views import bounded

DOCS = ROOT / 'docs/e5-supplement'
NATIVE = {
    'p1/routes': ['A+C', 'A_filtered+C', 'B+C'],
    'p1/blocks': ['C1', 'C2'],
    'p2/depth': ['K20', 'K50'],
    'p2/capacity': ['8B'],
    'p2/generators': ['Mistral', 'Coder', 'Gemma', 'Qwen2.5'],
}


def incremental(path):
    return 'numerics/incremental/' + Path(path).name


def table(path):
    with (DOCS/path).open() as f:
        return list(csv.DictReader(f))


class Publication(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = SWEProtocol().reports('test')

    def aligned(self, rows):
        for rec, meta in zip(rows, self.rows, strict=True):
            for k in ('dataset_row', 'position', 'repository', 'issue_id'):
                self.assertEqual(rec[k], str(meta[k]))

    def check_holm(self, paired):
        prior = 0.
        for i, pair in enumerate(sorted(paired, key=lambda row: float(row['p']))):
            self.assertTrue(0 < float(pair['p']) <= 1)
            prior = min(1., max(prior, (len(paired)-i)*float(pair['p'])))
            self.assertAlmostEqual(prior, float(pair['holm']), places=12)

    def check_table(self, cases, scores, paired=None, *, full_swe=True):
        if full_swe:
            self.aligned(cases)
        data = {}
        for s in scores:
            method = s['method']
            self.assertEqual(int(s['n']), len(cases))
            vals = data[method] = np.array([float(r[method + '_AP']) for r in cases])
            self.assertAlmostEqual(vals.mean(), float(s['MAP@10']), places=12)
            self.assertTrue(np.all((0 <= vals) & (vals <= 1)))
            flags = [[int(v) for v in r[method + '_failed'].split('/')] for r in cases]
            self.assertTrue(np.isin(flags, [0, 1]).all())
            self.assertEqual('/'.join(map(str, np.sum(flags, axis=0))), s['failed_by_seed'])
            self.assertTrue(np.all(vals[np.all(flags, axis=1)] == 0))
        if paired:
            self.check_holm(paired)
            for pair in paired:
                self.assertEqual(int(pair['n']), len(cases))
                d = data[pair['left']] - data[pair['right']]
                self.assertAlmostEqual(d.mean(), float(pair['delta']), places=12)
                self.assertEqual((sum(d > 1e-12), sum(abs(d) <= 1e-12), sum(d < -1e-12)),
                                 tuple(int(pair[k]) for k in ('wins', 'ties', 'losses')))
                repos = np.array([r['repository'] for r in cases])
                macro = fmean([d[repos == repo].mean() for repo in set(repos)])
                self.assertAlmostEqual(macro, float(pair['macro_delta']), places=12)

    def test_frozen_cases(self):
        cases = table('p0/test-cases.csv')
        for name in ('external', 'test-components'):
            self.check_table(cases, table(f'p0/{name}.csv'), table(f'p0/{name}-paired.csv'))
        for case, ref in zip(cases, table('../shared-lora-mixed/test-cases.csv'), strict=True):
            self.assertEqual(case['position'], ref['position'])
            self.assertAlmostEqual(float(case['E5_AP']), float(ref['E5_20261203_MAP@10']))
            self.assertAlmostEqual(float(case['Max_AP']), float(ref['E5_20261203_max_MAP@10']))
        self.assertEqual([r['position'] for r in cases if r['E5_failed'] == '1'], ['1274'])

    def test_single_route_and_evidence_controls(self):
        original = table('p0/test-cases.csv')
        for experiment, reference in [('routes', 'AB+C'), ('blocks', 'C3'), ('bounds', 'E5')]:
            cases = table(f'p1/{experiment}-cases.csv')
            self.check_table(cases, table(f'p1/{experiment}.csv'), table(f'p1/{experiment}-paired.csv'))
            for r, e5 in zip(cases, original, strict=True):
                self.assertEqual(r[reference + '_AP'], e5['E5_AP'])
                if experiment == 'routes':
                    self.assertEqual(r['A+C_failed'], '0')
                    self.assertEqual(r['B+C_failed'], e5['E5_failed'])
                elif experiment == 'blocks':
                    self.assertEqual(r['C3_Max_AP'], e5['Max_AP'])
        for k, (low, high) in json.loads((DOCS/'p1/bounds-audit.json').read_bytes())['observed'].items():
            if k in ('clip12', 'minmax'):
                self.assertTrue(0 <= low <= high <= 1)

    def test_projects(self):
        full = table('p0/external.csv')
        projects = table('p0/projects.csv')
        self.assertEqual(len(projects), 12 * len(full))
        for row in full:
            local = [p for p in projects if p['method'] == row['method']]
            sizes = [int(p['n']) for p in local]
            self.assertEqual(sum(sizes), 1294)
            for k in ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10'):
                self.assertAlmostEqual(float(row[k]), fmean([float(p[k]) for p in local], weights=sizes))

    def test_leave_one_project_out(self):
        cases = table('p0/test-cases.csv')
        projects = table('p0/project-paired.csv')
        macro = table('p0/project-macro.csv')
        self.assertEqual((len(projects), len(macro)), (72, 6))
        self.check_holm(macro)
        for t in macro:
            method = t['method']
            diff = np.array([float(c['E5_AP']) - float(c[method + '_AP']) for c in cases])
            rows = [r for r in projects if r['method'] == method]
            self.assertEqual(len({r['repository'] for r in rows}), 12)
            self.assertAlmostEqual(fmean(float(r['delta']) for r in rows), float(t['macro']))
            self.assertAlmostEqual(sum(float(r['contribution']) for r in rows), float(t['micro']))
            for r in rows:
                ix = np.array([c['repository'] == r['repository'] for c in cases])
                self.assertAlmostEqual(diff[ix].mean(), float(r['delta']))
                self.assertAlmostEqual(diff[~ix].mean(), float(r['excluding_project']))
            self.assertEqual(int(t['positive']), 12)
            self.assertEqual(float(t['p']), 2 / 2**12)

    def test_external_robustness(self):
        cases, mask = table('p0/test-cases.csv'), table('p0/robustness/membership.csv')
        full = {s['method']: s for s in table('p0/external.csv')}
        old = json.loads((ROOT/'configs/experiments/selections/crossproject_500_seed20261111.json').read_bytes())
        seen = {str(r['dataset_row']) for r in old['samples']}
        for r, m in zip(cases, mask, strict=True):
            self.assertEqual(m['position'], r['position'])
            self.assertEqual(m['outside_old500'] == '1', r['dataset_row'] not in seen)
            self.assertEqual(m['all_success'] == '1', all('1' not in r[n + '_failed'] for n in full))
        contrasts = table('p0/robustness/sensitivity.csv')
        self.assertEqual(len(contrasts), 12)
        self.check_holm(contrasts)
        for t in contrasts:
            group = [r for r, m in zip(cases, mask, strict=True) if m[t['subset']] == '1']
            self.assertEqual(len(group), int(t['n']))
            e5, ref = [fmean(float(r[n + '_AP']) for r in group) for n in ('E5', t['method'])]
            self.assertAlmostEqual(e5 - ref, float(t['delta']), places=12)
        metrics = table('p0/robustness/all-metrics.csv')
        self.assertEqual(len({(t['method'], t['metric']) for t in metrics}), 36)
        self.check_holm(metrics)
        for t in metrics:
            k = t['metric']
            self.assertAlmostEqual(float(full['E5'][k]) - float(full[t['method']][k]), float(t['delta']), places=12)

    def test_depth(self):
        cases = table('p2/depth-cases.csv')
        scores = table('p2/depth.csv')
        self.check_table(cases, scores, table('p2/depth-paired.csv'))
        for r, e5 in zip(cases, table('p0/test-cases.csv'), strict=True):
            self.assertEqual(r['K10_AP'], e5['E5_AP'])
            for arm in ('K10', 'K20', 'K50'):
                self.assertEqual(r[arm + '_failed'], e5['E5_failed'])
        counts = json.loads((DOCS/'p2/depth-audit.json').read_bytes())['scores']
        self.assertEqual(counts['max'], 0)
        self.assertEqual([counts['joint_'+k] for k in ('K10', 'K20', 'K50')], [12930, 25860, 64451])
        self.assertEqual(counts['joint_K50'] + counts['joint_K20'], counts['joint'])
        hits = {r['method']: round(float(r['Top10'])*len(cases)) for r in scores}
        self.assertEqual(hits['K10'], 1227)
        for arm in ('K20', 'K50'):
            self.assertEqual(hits[arm] - hits['K10'], counts[arm+'_hits_gained'] - counts[arm+'_hits_lost'])

    def test_gate(self):
        cases = table('p2/gate-cases.csv')
        self.check_table(cases, table('p2/gate.csv'), table('p2/gate-paired.csv'))
        for r, d in zip(cases, table('p2/depth-cases.csv'), strict=True):
            self.assertEqual((r['E5_AP'], r['K50_AP']), (d['K10_AP'], d['K50_AP']))
        audit = json.loads((DOCS/'p2/gate-audit.json').read_bytes())
        self.assertEqual(hashlib.sha256((DOCS/'p2/depth-audit.json').read_bytes()).hexdigest(), audit['depth_audit'])

    def test_fixed_depth(self):
        cases = table('p2/depth-fixed-cases.csv')
        scores = table('p2/depth-fixed.csv')
        pairs = table('p2/depth-fixed-paired.csv')
        self.assertEqual((len(scores), len(pairs)), (6, 7))
        self.check_table(cases, scores, pairs)
        for row, original in zip(cases, table('p2/depth-cases.csv'), strict=True):
            for k, v in original.items():
                self.assertEqual(row[k], v)
        first_ten = [s for s in scores if s['method'].startswith('K10')]
        self.assertEqual(len(first_ten), 3)
        for metric in ('Top10', 'Recall@10'):
            self.assertEqual(len({s[metric] for s in first_ten}), 1)
        delta = {(r['left'],r['right']): float(r['delta']) for r in pairs}
        for r in table('p2/depth-paired.csv'):
            source = r['left']
            prefix = 'K10_from' + source[1:]
            self.assertAlmostEqual(delta[source, prefix] + delta[prefix, 'K10'], float(r['delta']))
        audit = json.loads((DOCS/'p2/depth-fixed-audit.json').read_bytes())
        self.assertTrue(audit['post_hoc'])
        self.assertEqual(hashlib.sha256((DOCS/'p2/depth-audit.json').read_bytes()).hexdigest(), audit['depth_audit'])

    def test_capacity(self):
        cases, scores = table('p2/capacity-cases.csv'), table('p2/capacity.csv')
        self.check_table(cases, scores, table('p2/capacity-paired.csv'))
        for r, ref, e5 in zip(cases, table('../shared-lora/cases.csv'), table('p0/test-cases.csv'), strict=True):
            self.assertEqual(r['position'], ref['position'])
            self.assertAlmostEqual(float(r['0.6B_AP']), float(ref['E0_MAP@10']))
            self.assertAlmostEqual(float(r['4B_AP']), float(ref['E4_MAP@10']))
            self.assertEqual((r['E5_AP'], r['E5_Max_AP']), (e5['E5_AP'], e5['Max_AP']))
            for v in scores:
                self.assertEqual(r[v['method'] + '_failed'], e5['E5_failed'])
        totals = json.loads((DOCS/'p2/capacity-audit.json').read_bytes())['scores']
        self.assertEqual((totals['max'], totals['joint']), (179644, 12930))
        totals = json.loads((DOCS/'numerics/incremental/capacity-audit.json').read_bytes())['scores']
        self.assertEqual((totals['max_total'], totals['joint_total']), (179644, 12930))
        self.assertEqual((totals['max_fresh'], totals['joint_fresh']), (81792, 4453))

    def test_generators(self):
        cases, scores = table('p2/generators-cases.csv'), table('p2/generators.csv')
        self.check_table(cases, scores, table('p2/generators-paired.csv'))
        models = ['Qwen3', 'Mistral', 'Coder', 'Gemma', 'Qwen2.5']
        self.assertEqual(len(scores), len(models)*3)
        old = table('legacy/b0-generators-cases.csv')
        for r, historic, routes in zip(cases, old, table('p1/routes-cases.csv'), strict=True):
            for suffix, ref in [('_B', 'B'), ('_AB', 'AB'), ('', 'AB+C')]:
                self.assertEqual(r['Qwen3'+suffix+'_AP'], routes[ref+'_AP'])
                for name in models:
                    self.assertEqual(r[name+suffix+'_failed'], historic[name+'_failed'])
        common = [r for r in cases if all(r[n+'_failed'] == '0' for n in models)]
        self.assertEqual(len(common), 1232)
        self.check_table(common, table('p2/generators-common.csv'), table('p2/generators-common-paired.csv'),
                         full_swe=False)

    def test_ghrb(self):
        cases, scores = table('p2/ghrb-cases.csv'), table('p2/ghrb.csv')
        coverage = table('p2/ghrb-coverage.csv')
        self.assertEqual([int(r['dataset_row']) for r in cases], list(range(134)))
        self.assertEqual(len({r['repository'] for r in cases}), 16)
        for r, c in zip(cases, coverage, strict=True):
            self.assertEqual((c['position'], c['repository']), (r['position'], r['repository']))
            self.assertTrue(0 <= int(c['in_top10']) <= int(c['in_AB']) <= int(c['in_pool']) <= int(c['labels']))
            self.assertEqual(int(c['in_top10']) > 0, float(r['E5_AP']) > 0)
        self.assertEqual([sum(int(r[k]) for r in coverage) for k in ('labels','in_pool','truncated')], [622,618,40])
        for scope, size in [('all', 134), ('common', 75), ('development', 56), ('validation', 78)]:
            selected = [r for r, c in zip(cases, coverage, strict=True) if scope == 'all' or
                        (scope == 'common' and all(v == '0' for k,v in r.items() if k.endswith('_failed')))
                        or c['partition'] == scope]
            self.assertEqual(len(selected), size)
            tests = table(f'p2/ghrb-{scope}-paired.csv') if scope in ('all','common') else None
            self.check_table(selected, [r for r in scores if r['scope']==scope], tests, full_swe=False)
        for s in scores:
            if s['scope'] == 'successful':
                valid = [r for r in cases if r[s['method'] + '_failed'] == '0']
                self.check_table(valid, [s], full_swe=False)
        projects = table('p2/ghrb-projects.csv')
        self.assertEqual(len(projects), 16*12)
        for s in scores:
            if s['scope'] == 'all':
                local = [r for r in projects if r['method'] == s['method']]
                self.assertAlmostEqual(sum(float(r['MAP@10'])*int(r['n']) for r in local)/134, float(s['MAP@10']))

    def test_grid_and_controls(self):
        for split in ('test', 'validation'):
            rows = table(f'p0/{split}-weights.csv')
            self.assertEqual(len(rows), 378 if split == 'validation' else 4)
            self.assertEqual(len({(r['beta'], r['prior_weight']) for r in rows}), len(rows))
            self.assertEqual(len({(r['Top10'], r['Recall@10']) for r in rows}), 1)
            base, = [r for r in rows if r['name'] == 'default']
            self.assertEqual((base['beta'], base['prior_weight'], int(base['order_changed'])), ('0.25', '4', 0))
            self.assertEqual(sum(bool(r['name']) for r in rows), 4)
            for r in rows:
                self.assertAlmostEqual(float(r['MAP@10'])-float(base['MAP@10']), float(r['delta_map']))

    def test_figures(self):
        from plot_e5_weights import render as grid
        from plot_e5_effects import render as effects
        for name, generate in [('effects.svg', effects), ('p0/grid.svg', grid)]:
            svg = generate()
            self.assertEqual(svg, (DOCS / name).read_text())
            ElementTree.fromstring(svg)
        plot = ElementTree.parse(DOCS/'p0/project-delta.svg')
        self.assertTrue(plot.getroot().tag.endswith('svg'))

    def test_all_bounded_scores(self):
        main = {s['method']: s for s in table('p1/bounds.csv')}
        for split, count in [('validation', 400), ('test', 1294)]:
            controls = [r for r in table('p1/bounds-history.csv') if r['split'] == split]
            self.assertEqual({r['method'] for r in controls}, {'affine','clip8','tanh8','clip12','minmax04','minmax'})
            self.assertEqual(len({r['Top10'] for r in controls}), 1)
            for row in controls:
                self.assertEqual(int(row['n']), count)
                self.assertTrue(0 <= float(row['low']) <= float(row['high']) <= 1)
                if row['method'] == 'affine':
                    self.assertEqual(int(row['changed']), 0)
                if split == 'test' and row['method'] in main:
                    self.assertEqual(row['MAP@10'], main[row['method']]['MAP@10'])

    def test_published_checksums_and_costs(self):
        audit = json.loads((DOCS/'p0/protocol.json').read_bytes())
        for name, checksum in audit['files'].items():
            self.assertEqual(hashlib.sha256((DOCS/'p0'/name).read_bytes()).hexdigest(), checksum)
        training = json.loads((DOCS/'p0/training.json').read_bytes())
        self.assertAlmostEqual(training['through_final_validation_s'],
                               training['train_including_overhead_s'] + training['development_s'])
        self.assertEqual(training['epochs'][-1]['end_step'], 444)
        trials = table('p0/training-search.csv')
        self.assertEqual(len({(r['seed'], r['eta'], r['epoch']) for r in trials}), 12)
        self.assertEqual(len({r['log_sha256'] for r in trials}), 4)
        selected = [r for r in trials if (r['seed'], r['eta']) == ('20261203', '0.125')]
        for row, ref in zip(selected, training['epochs'], strict=True):
            for k, v in ref.items():
                self.assertAlmostEqual(float(row[k]), v)
        timing = table('p0/inference.csv')
        for split in ('validation', 'test'):
            a, b, total = [r for r in timing if r['split'] == split]
            for k in ('total_seconds', 'tokens', 'scores', 'mean_seconds'):
                self.assertAlmostEqual(float(a[k]) + float(b[k]), float(total[k]))
        shards = table('p0/inference-shards.csv')
        self.assertEqual([int(r['shard']) for r in shards], list(range(4)))
        self.assertEqual(sum(int(r['reports']) for r in shards), len(self.rows))
        self.assertEqual(sum(int(r['successful']) for r in shards), int(total['reports']))
        self.assertEqual(sum(int(r['tokens']) for r in shards), int(total['tokens']))
        self.assertAlmostEqual(sum(float(r['scoring_seconds']) for r in shards), float(total['total_seconds']))
        span = max(datetime.fromisoformat(r['end']) for r in shards) - min(datetime.fromisoformat(r['start']) for r in shards)
        self.assertAlmostEqual(span.total_seconds(), training['test_shard_span_s'])
        for i, r in enumerate(shards):
            self.assertEqual(int(r['reports']), len(self.rows[i::4]))
            self.assertEqual(int(r['successful']), sum(q['position'] != 1274 for q in self.rows[i::4]))
            self.assertTrue(float(r['scoring_seconds']) <= float(r['worker_seconds']) <= float(r['allocated_seconds']))
            self.assertAlmostEqual(float(r['mean_seconds'])*int(r['successful']), float(r['scoring_seconds']))

    def test_historical_split(self):
        history = table('legacy/scores.csv')
        self.check_table(table('legacy/test-cases.csv'), [r for r in history if r['split'] == 'test'])
        for model, expected in [('raw', .687220), ('4B_C', .741035), ('8B_C', .748016)]:
            values = [r for r in history if r['method'] == model]
            self.assertEqual([int(r['n']) for r in values], [600, 400, 1294])
            self.assertEqual(round(fmean([float(r['MAP@10']) for r in values], weights=[600,400,1294]),6), expected)

    def test_historical_generators(self):
        cases = table('legacy/b0-generators-cases.csv')
        scores = table('legacy/b0-generators.csv')
        self.check_table(cases, [r for r in scores if r['scope'] == 'all'])
        common = [r for r in cases if all(v == '0' for k,v in r.items() if k.endswith('_failed'))]
        self.assertEqual(len(common), 1232)
        self.check_table(common, [r for r in scores if r['scope'] == 'common'], full_swe=False)
        for s in scores:
            if s['scope'] == 'successful':
                valid = [r for r in cases if r[s['method'] + '_failed'] == '0']
                self.check_table(valid, [s], full_swe=False)

    def test_batch_audit(self):
        from check_e5_batches import select
        positions = {str(r['position']) for r in select(self.rows)}
        self.assertEqual(len(positions), 24)
        published, cached = {}, {}
        for path in NATIVE:
            for prefix, cases in [(path, published), (incremental(path), cached)]:
                for r in table(prefix+'-cases.csv'):
                    if r['position'] in positions:
                        cases.setdefault(r['position'], {}).update(r)
        rows = table('numerics/batch-check.csv')
        arms = {a for group in NATIVE.values() for a in group} | {'C3'}
        self.assertEqual(len(rows), len(arms)*24)
        self.assertEqual({(r['arm'],r['position']) for r in rows}, {(a,i) for a in arms for i in positions})
        for r in rows:
            ref = published[r['position']]
            name = r['arm']
            self.assertEqual(r['repository'], ref['repository'])
            self.assertAlmostEqual(float(r['fresh_ap']), float(ref[name+'_AP']))
            self.assertAlmostEqual(float(r['cached_ap']), float(cached[r['position']][name+'_AP']))
            self.assertEqual(r['status'] == 'failed', ref[name+'_failed'] == '1')
            if r['changed_top10_order'] == '0':
                self.assertEqual(r['cached_ap'], r['fresh_ap'])
            if name == 'C3':
                self.assertTrue(all(v == '0' for k,v in r.items() if k.startswith('changed_')))

    def test_native_drift(self):
        for path, names in NATIVE.items():
            prior = incremental(path)
            old, current = table(prior+'-cases.csv'), table(path+'-cases.csv')
            before = table(prior+'.csv')
            self.check_table(old, before, table(prior+'-paired.csv'))
            self.aligned(current)
            audit = json.loads((DOCS/(path+'-audit.json')).read_bytes())
            self.assertEqual(audit['incremental_audit'], hashlib.sha256((DOCS/(prior+'-audit.json')).read_bytes()).hexdigest())
            self.assertEqual(audit['audit_reports'], 24)
            self.assertEqual(set(audit['cases']), {f"{r['position']:04d}.json" for r in self.rows})
            rows = table(path+'-batch.csv')
            self.assertCountEqual([r['method'] for r in rows], names)
            for r in rows:
                n = r['method']
                self.assertEqual(int(r['n']), len(current))
                a, b = (np.array([float(c[n+'_AP']) for c in data]) for data in (old, current))
                self.assertAlmostEqual(a.mean(), float(r['incremental']), places=12)
                self.assertAlmostEqual(b.mean(), float(r['native']), places=12)
                self.assertAlmostEqual((b-a).mean(), float(r['delta']), places=12)
                self.assertEqual(int(r['ap_changed']), int((a != b).sum()))
                for k in ('ap_changed', 'changed_top10_set', 'changed_first'):
                    self.assertLessEqual(int(r[k]), int(r['changed_top10_order']))
                self.assertLessEqual(int(r['top1_up']) + int(r['top1_down']), int(r['changed_first']))
                self.assertEqual([c[n+'_failed'] for c in current], [c[n+'_failed'] for c in old])
        prior = incremental('p2/gate')
        self.check_table(table(prior+'-cases.csv'), table(prior+'.csv'), table(prior+'-paired.csv'))
        prior = incremental('p2/generators')
        common = [r for r in table(prior+'-cases.csv') if all(v=='0' for k,v in r.items() if k.endswith('_failed'))]
        self.check_table(common, table(prior+'-common.csv'), table(prior+'-common-paired.csv'), full_swe=False)

    def test_native_costs(self):
        for path, names in NATIVE.items():
            counts = json.loads((DOCS/(path+'-audit.json')).read_bytes())['scores']
            times = table(path+'-timing.csv')
            methods = {r['method']: r for r in table(path+'.csv')}
            for role in ('max', 'joint'):
                self.assertEqual(sum(int(r['scores']) for r in times if r['phase'] == role), counts[role])
            self.assertEqual({r['method'] for r in times}, set(names))
            for name in names:
                phases = {r['phase']: r for r in times if r['method'] == name}
                self.assertEqual(set(phases), {'joint'} if path == 'p2/depth' else {'max', 'joint', 'both'})
                for r in phases.values():
                    successful = len(self.rows) - int(methods[name]['failed_by_seed'])
                    self.assertEqual(int(r['successful']), successful)
                    self.assertAlmostEqual(float(r['mean_seconds'])*successful, float(r['total_seconds']))
                    self.assertTrue(0 < float(r['median_seconds']) <= float(r['p95_seconds']))
                    self.assertTrue(0 < int(r['scores']) < int(r['tokens']))
                if 'both' in phases:
                    for k in ('total_seconds', 'scores', 'tokens'):
                        self.assertAlmostEqual(float(phases['max'][k]) + float(phases['joint'][k]),
                                               float(phases['both'][k]))


class Ranking(unittest.TestCase):
    def test_max_gate_ties_and_tail(self):
        order = [str(i) for i in range(50)]
        z = dict.fromkeys(order, 0.)
        u = dict(z, **{'10': 20., '20': 40.})
        p = dict(z)
        self.assertEqual(component_order((order, z, u, p), (.75, .25, 4)), order)
        for k, first in [(10, '0'), (20, '10'), (50, '20')]:
            ranked = rerank(order, z, u, p, k)
            self.assertEqual(ranked[0], first)
            self.assertEqual(ranked[k:], order[k:])
        with self.assertRaises(ValueError):
            rerank(order, z, {}, p, 20)

    def test_bounds_and_no_signal(self):
        order = ['b', 'a']
        flat = dict.fromkeys(order, 1.)
        for name in ('minmax', 'clip12'):
            ranked, scores = bounded((order, flat, flat, flat), name)
            self.assertEqual(ranked, order)
            self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
            self.assertEqual(bounded(([], {}, {}, {}), name)[0], [])

    def test_score_cache_respects_joint_packet(self):
        docs = {c: dict(chunk_id=c, file_path='p', embedding_text=c) for c in 'abc'}
        views = {v: dict(chunks={'p': list(v)}, prior={'p': 0}) for v in ('ab', 'ba', 'ac')}
        reuse = dict(max={}, joint={})

        def mock_score(model, query, texts, role, joint):
            return [1.] * len(texts), dict(rows=len(texts))
        with patch('score_e5_views.score', side_effect=mock_score):
            rec = compute(object(), 'q', docs, views, reuse)
        self.assertEqual(rec['cost']['max']['rows'], 3)
        self.assertEqual(rec['cost']['joint']['rows'], 2)
        self.assertEqual(compute(None, 'q', docs, views, dict(max={}, joint={}), rec), rec)
        rec['ranks']['ac']['ranking'] = []
        with self.assertRaises(ValueError):
            compute(None, 'q', docs, views, dict(max={}, joint={}), rec)


if __name__ == '__main__':
    unittest.main()
