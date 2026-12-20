"""Recompute published E5 sensitivity, query and timing tables without model files."""
import csv
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
from pathlib import Path
from statistics import mean, median
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / 'docs/e5-additional'
METRICS = ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10')
HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:
    sys.path.insert(0, str(ROOT/'src'))
    from bug_localization.paired_statistics import inference


def rows(name):
    with (DOC / (name+'.csv')).open(encoding='utf-8', newline='') as f:
        return list(csv.DictReader(f))


def config(name):
    return json.loads((ROOT / f'configs/experiments/{name}_v1.json').read_bytes())


def by_position(split):
    protocol = config('swe_protocol')
    selection = json.loads((ROOT / protocol['selection']).read_bytes())['samples']
    return {str(i):selection[i-1]['repository'] for i in protocol['positions'][split]}


def p95(values):
    ordered = sorted(values)
    q = .95*(len(values)-1)
    left = int(q)
    return ordered[left]+(q-left)*(ordered[min(len(ordered)-1,left+1)]-ordered[left])


class Evidence(unittest.TestCase):
    def test_hashes(self):
        files = []
        for source in ('sensitivity','online','matched'):
            audit = json.loads((DOC / f'{source}-audit.json').read_bytes())
            for filename, expected in audit['files'].items():
                self.assertEqual(hashlib.sha256((DOC/filename).read_bytes()).hexdigest(), expected)
                files.append(filename)
        self.assertEqual(sorted(files), sorted(p.name for p in DOC.glob('*.csv')))
        verification = json.loads((DOC/'index-replay.json').read_bytes())
        online = json.loads((DOC/'online-audit.json').read_bytes())
        matched = json.loads((DOC/'matched-audit.json').read_bytes())
        sensitivity = json.loads((DOC/'sensitivity-audit.json').read_bytes())
        self.assertEqual(sensitivity['protocol']['config'],config('e5_sensitivity'))
        self.assertEqual((sensitivity['settings'],sensitivity['predictions'],
                          sensitivity['archived'],sensitivity['new']),(14,11200,8,20))
        for filename, expected in [
            ('experiments/train_e5_sensitivity.py',sensitivity['protocol']['code']),
            ('experiments/run_e5_online.py',online['protocol']['code']),
            ('experiments/prepare_e5_index.py',verification['builder']),
            ('analysis/check_e5_index.py',verification['replay']),
            ('experiments/benchmark_e5_capacity.py',matched['protocol']['code']),
        ]:
            self.assertEqual(hashlib.sha256((ROOT/'scripts'/filename).read_bytes()).hexdigest(),expected)
        self.assertEqual(verification['builder'],online['protocol']['builder'])
        self.assertEqual(matched['protocol']['timing'],online['protocol']['code'])
        self.assertEqual(verification['indices'],online['protocol']['indices'])
        self.assertEqual(verification['reports'],1294)
        self.assertEqual(verification['snapshots'],1257)
        self.assertEqual(online['protocol']['hardware'],matched['protocol']['hardware'])
        self.assertEqual(online['protocol']['config'],config('e5_inference'))
        self.assertEqual(matched['protocol']['plan'],config('e5_inference')['capacity'])

    def check_pair(self, report, deltas, projects, cfg):
        self.assertEqual(int(report['n']), len(deltas))
        self.assertAlmostEqual(float(report['delta']), mean(deltas), places=12)
        self.assertEqual(int(report['wins']), sum(x>1e-12 for x in deltas))
        self.assertEqual(int(report['losses']), sum(x < -1e-12 for x in deltas))
        self.assertEqual(int(report['ties']), sum(abs(x)<=1e-12 for x in deltas))
        self.assertTrue(0 <= float(report['p']) <= float(report['holm']) <= 1)
        if HAS_NUMPY:
            results = inference(deltas,projects,**cfg['statistics'])
            self.assertAlmostEqual(float(report['p']),results['p_two_sided_paired_randomization'],places=12)
            for field,value in zip(('low','high'),results['ci95_project_stratified_bootstrap'],strict=True):
                self.assertAlmostEqual(float(report[field]),value,places=12)

    def check_holm(self, tests):
        ordered = sorted(tests, key=lambda t:float(t['p']))
        previous = 0.
        for i, t in enumerate(ordered):
            previous = min(1., max(previous, float(t['p'])*(len(ordered)-i)))
            self.assertAlmostEqual(previous, float(t['holm']))

    def test_validation(self):
        cfg = config('e5_sensitivity')
        dev = by_position('validation')
        expected = {('reference' if x==cfg['reference'][axis] else f'{axis}_{x}'):
                    dict(cfg['reference'], **{axis:x}) for axis,xs in cfg['axes'].items() for x in xs}
        seeds = [str(s) for s in cfg['seeds']]
        cases = rows('sensitivity-cases')
        group = defaultdict(dict)
        for r in cases:
            self.assertEqual(dev[r['position']],r['repository'])
            group[r['setting'],r['seed']][r['position']] = r
        self.assertEqual(len(cases),11200)
        self.assertEqual(set(group),{(n,s) for n in expected for s in seeds})
        summary = rows('sensitivity')
        trials = rows('sensitivity-seeds')
        self.assertEqual(len({r['adapter'] for r in trials}),28)
        self.assertEqual(Counter(r['source'] for r in trials),dict(new=20,archived=8))
        self.assertEqual({r['setting'] for r in summary},set(expected))
        self.assertEqual(len(summary),14)
        for t in summary+trials:
            name = t['setting']
            self.assertEqual({k:float(t[k]) for k in cfg['reference']},expected[name])
            self.assertEqual(int(t['alpha']),2*int(t['rank']))
            self.assertEqual(int(t['trainable']),143360*int(t['rank']))
            self.assertAlmostEqual(float(t['train_total']),float(t['train_label'])+
                                   float(t['eta'])*float(t['train_kd']),places=6)
            if 'seed' not in t:
                for key in ('train_total','train_label','train_kd'):
                    self.assertAlmostEqual(float(t[key]),mean(float(r[key]) for r in trials
                                                             if r['setting']==name),places=12)
            for k in (*METRICS,'Max_MAP@10'):
                scores = []
                for s in [t['seed']] if 'seed' in t else seeds:
                    self.assertEqual(set(group[name,s]),set(dev))
                    scores.append(mean(float(v[k]) for v in group[name,s].values()))
                    if k=='MAP@10' and 'seed' not in t:
                        self.assertAlmostEqual(scores[-1],float(t['MAP_'+s]),places=12)
                self.assertAlmostEqual(mean(scores),float(t[k]),places=12)
        tests = rows('sensitivity-paired')
        self.assertEqual(len(tests),13)
        self.check_holm(tests)
        for test in tests:
            key = test['contrast'].removesuffix('-reference')
            deltas = [mean(float(group[key,s][pos]['MAP@10'])-float(group['reference',s][pos]['MAP@10'])
                           for s in seeds) for pos in dev]
            self.check_pair(test,deltas,list(dev.values()),cfg)

    def test_query(self):
        cfg = config('e5_inference')
        test = by_position('test')
        cases = rows('query-cases')
        self.assertEqual(len(cases),len(test)*2*4)
        scores = {}
        for r in cases:
            self.assertEqual(test[r['position']],r['repository'])
            self.assertIn(r['status'],('ok','failed'))
            scores[r['arm']+'_'+r['stage'],r['position']] = r
            if r['status']=='failed':
                self.assertTrue(all(float(r[m])==0 for m in METRICS))
        self.assertEqual(len(scores),len(cases))
        costs = {(r['arm'],r['position']):r for r in rows('online-cases')}
        common = [p for p in test if all(costs[a,p]['status']=='ok' for a in cfg['arms'])]
        similar = [p for p in common if abs(int(costs['hypothesis',p]['B_tokens'])-
                   int(costs['rewrite',p]['B_tokens']))<=cfg['max_length_gap']]
        scopes = dict(all=list(test),common=common,similar_length=similar)
        overlap = rows('query-overlap-cases')
        self.assertEqual(len(overlap),len(common)*4)
        for item in rows('query-overlap'):
            pairs = [r for r in overlap if r['arm']==item['arm'] and r['k']==item['k']]
            self.assertEqual([r['position'] for r in pairs],common)
            for k in ('shared','jaccard','union_recall'):
                self.assertAlmostEqual(float(item[k]),mean(float(r[k]) for r in pairs))
            for k in ('a_miss','recovered','added_files','lost_files'):
                self.assertEqual(int(item[k]),sum(int(r[k]) for r in pairs))
            self.assertTrue(all(int(r['recovered']) <= int(r['a_miss']) for r in pairs))
        for t in rows('query'):
            sample = [scores[t['method'],p] for p in scopes[t['scope']]
                      if t['repository'] in ('all',test[p])]
            self.assertEqual(int(t['n']),len(sample))
            self.assertEqual(int(t['failed_by_seed']),sum(r['status']=='failed' for r in sample))
            for k in (*METRICS,'Top50','Recall@50'):
                self.assertAlmostEqual(float(t[k]),mean(float(r[k]) for r in sample),places=12)
        for scope in ('all','common'):
            checks = [t for t in rows('query-paired') if t['scope']==scope]
            self.assertEqual([r['contrast'] for r in checks],cfg['contrasts'])
            self.check_holm(checks)
            for t in checks:
                stage = t['contrast']
                sample = scopes[scope]
                self.check_pair(t,[float(scores['hypothesis_'+stage,p]['MAP@10'])-
                                   float(scores['rewrite_'+stage,p]['MAP@10']) for p in sample],
                                [test[p] for p in sample],cfg)
        audit = rows('online-replay')
        self.assertEqual([r['position'] for r in audit],list(test))
        self.assertAlmostEqual(mean(float(r['original_AP']) for r in audit),.7641782457441592,places=12)
        for r in audit:
            self.assertEqual(float(r['rerun_AP']),float(scores['hypothesis_ABC',r['position']]['MAP@10']))
            self.assertEqual(r['rerun_AP'],r['original_AP'])
            if r['status']=='ok':
                self.assertEqual((r['query_equal'],r['head_equal']),('1','1'))
            for k in ('A_error','B_error'):
                if r[k]:
                    self.assertLess(float(r[k]),2e-5)

    def check_time(self,row,values):
        self.assertEqual(len(values),int(row['successful']))
        for name,func in [('mean',mean),('median',median),('p95',p95),('total',sum)]:
            self.assertAlmostEqual(float(row[name+'_seconds']),func(values),places=7)

    def test_online_timing(self):
        test = by_position('test')
        costs = rows('online-cases')
        self.assertEqual(len(costs),len(test)*2)
        self.assertEqual(Counter((r['arm'],r['order']) for r in costs),
                         {(a,o):647 for a in ('hypothesis','rewrite') for o in ('1','2')})
        for r in costs:
            self.assertEqual(r['repository'],test[r['position']])
            self.assertGreater(float(r['total']),0)
            if r['status']=='ok':
                self.assertAlmostEqual(float(r['total']),sum(float(r[k]) for k in
                                        ('generation','retrieval','reranking')),places=7)
                self.assertAlmostEqual(float(r['retrieval']),sum(float(r[k]) for k in
                                        ('encoding','search','assembly')),places=7)
            else:
                self.assertTrue(r['error'])
                self.assertEqual(r['generation'],r['total'])
        for row in rows('online-timing'):
            phase = row['phase']
            values = [float(r['total' if phase=='total_all' else phase]) for r in costs
                      if r['arm']==row['method'] and (phase=='total_all' or r['status']=='ok')]
            self.check_time(row,values)
        pairs = {(r['arm'],r['position']):r for r in costs}
        both = [p for p in test if all(pairs[k,p]['status']=='ok' for k in ('hypothesis','rewrite'))]
        ratio, = rows('online-ratio')
        left, right = [mean(float(pairs[k,p]['total']) for p in both) for k in ('hypothesis','rewrite')]
        self.assertEqual(int(ratio['n']),len(both))
        self.assertAlmostEqual(left/right,float(ratio['ratio']))
        self.assertAlmostEqual(left-right,float(ratio['seconds_delta']))

    def test_matched_timing(self):
        plan = config('e5_inference')['capacity']
        test = by_position('test')
        cases = rows('matched-cases')
        self.assertEqual(len(cases),plan['sample_size']*plan['passes']*len(plan['models']))
        inputs, groups = {}, defaultdict(dict)
        for r in cases:
            pos = r['position']
            self.assertEqual(r['repository'],test[pos])
            self.assertEqual(int(r['joint_rows']),10)
            load = tuple(r[k] for k in ('workload','max_tokens','joint_tokens','max_rows','joint_rows'))
            self.assertEqual(inputs.setdefault(pos,load),load)
            self.assertAlmostEqual(float(r['max'])+float(r['joint']),float(r['both']))
            groups[r['method'],pos][r['trial']] = r
        self.assertEqual(len(inputs),plan['sample_size'])
        self.assertEqual({test[p] for p in inputs},set(test.values()))
        audit = json.loads((DOC/'matched-audit.json').read_bytes())
        self.assertEqual(list(inputs),list(map(str,audit['protocol']['positions'])))
        workloads = audit['protocol']['workload']
        warmup = set(map(str,audit['protocol']['warmup']))
        self.assertEqual(len(warmup),plan['warmup'])
        self.assertEqual(set(workloads)-set(inputs),warmup)
        self.assertEqual({p:load[0] for p,load in inputs.items()},{p:workloads[p] for p in inputs})
        self.assertEqual(audit['exact_repeats'],len(groups))
        self.assertEqual(sum(int(x[3]) for x in inputs.values()),26614)
        self.assertEqual(sum(int(x[1])+int(x[2]) for x in inputs.values()),18306593)
        self.assertEqual(len(groups),len(inputs)*len(plan['models']))
        for group in groups.values():
            self.assertEqual(int(group['1']['order'])+int(group['2']['order']),1+len(inputs))
        means = {}
        for row in rows('matched-timing'):
            name,phase = row['method'],row['phase']
            values = [mean(float(r[phase]) for r in groups[name,p].values()) for p in inputs]
            self.check_time(row,values)
            if phase=='both':
                means[name]=mean(values)
                self.assertEqual(float(row['peak_mib']),max(float(r['peak_mib']) for r in cases
                                                           if r['method']==name))
        for row in rows('matched-ratios'):
            self.assertAlmostEqual(float(row['ratio']),means[row['method']]/means[row['baseline']])


if __name__ == '__main__':
    unittest.main()
