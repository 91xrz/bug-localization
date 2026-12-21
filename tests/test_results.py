"""Recompute the additional E5 results using the fixed splits and published cases."""
from collections import Counter, defaultdict
import importlib.util
from statistics import mean, median
import unittest

from experiments.efficiency.plan import schedule
from experiments.sensitivity.distillation import training_plan
from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.evaluation.tables import METRICS, read_csv
from hyrer.hypothesis.generation import PROMPT_DIRECT

HAS_NUMPY = importlib.util.find_spec('numpy') is not None
if HAS_NUMPY:
    from hyrer.evaluation.statistics import inference, time_ratio_interval

RESULTS = ROOT / 'results'
SENSITIVITY = read_json(ROOT / 'experiments/sensitivity/distillation.json')
INFERENCE = read_json(ROOT / 'experiments/efficiency/inference.json')
CHECKPOINT = read_json(ROOT / 'configs/checkpoint.json')


def evidence(filename):
    if filename.startswith('query'):
        return RESULTS / 'rq2' / filename
    if filename.startswith('sensitivity'):
        return RESULTS / 'rq3' / filename
    return RESULTS / 'rq5' / filename


def rows(name):
    return read_csv(evidence(name + '.csv'))


def by_position(split):
    return {str(r['position']): r['repository'] for r in SWEProtocol().reports(split)}


def p95(values):
    ordered = sorted(values)
    q = .95*(len(values)-1)
    left = int(q)
    return ordered[left]+(q-left)*(ordered[min(len(ordered)-1,left+1)]-ordered[left])


class ResultVerificationTests(unittest.TestCase):
    def test_audits_match_release(self):
        for name in ('sensitivity', 'online', 'matched'):
            receipt = read_json(evidence(name + '-audit.json'))
            for filename, expected in receipt['files'].items():
                self.assertEqual(sha256_file(evidence(filename)), expected)
        verification = read_json(evidence('index-replay.json'))
        online = read_json(evidence('online-audit.json'))
        matched = read_json(evidence('matched-audit.json'))
        sensitivity = read_json(evidence('sensitivity-audit.json'))
        self.assertEqual(sensitivity['protocol']['config'], SENSITIVITY)
        self.assertEqual(sensitivity['scale'], CHECKPOINT['C']['scale'])
        self.assertEqual(SENSITIVITY['selection_sha256'], CHECKPOINT['C']['selection_sha256'])
        self.assertEqual((sensitivity['settings'], sensitivity['predictions'],
                          sensitivity['archived'], sensitivity['new']), (14, 11200, 8, 20))
        self.assertEqual(verification['manifest'], CHECKPOINT['manifest_sha256'])
        self.assertEqual(online['protocol']['manifest'], CHECKPOINT['manifest_sha256'])
        self.assertEqual(online['protocol']['prompts'],
                         dict(hypothesis=PROMPT_DIRECT, rewrite=INFERENCE['rewrite_prompt']))
        self.assertEqual(verification['builder'],online['protocol']['builder'])
        self.assertEqual(matched['protocol']['timing'],online['protocol']['code'])
        self.assertEqual(verification['indices'],online['protocol']['indices'])
        self.assertEqual(verification['reports'],1294)
        self.assertEqual(verification['snapshots'],1257)
        self.assertEqual(online['protocol']['hardware'],matched['protocol']['hardware'])
        self.assertEqual(online['protocol']['config'],INFERENCE)
        self.assertEqual(matched['protocol']['plan'],INFERENCE['capacity'])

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

    def test_training_configs_match_published_checkpoints(self):
        configs, points = training_plan(dict(objective='mixed', pair_seed=20261203))
        trials = {(r['setting'], int(r['seed'])): r for r in rows('sensitivity-seeds')}
        self.assertEqual((len(configs), len(points)), (20, 28))
        self.assertEqual({(p['setting'], p['seed']) for p in points}, set(trials))
        for point in points:
            trial = trials[point['setting'], point['seed']]
            run, epoch = point['adapter'].split('/')
            config = configs[run]
            self.assertEqual(point['config'], run + '.yaml')
            self.assertEqual(point['split'], 'validation')
            self.assertEqual(epoch, 'epoch' + trial['epoch'])
            self.assertGreaterEqual(config['epochs'], int(trial['epoch']))
            self.assertEqual(config['pair_seed'], 20261203)
            self.assertEqual(config['learning_rate'], float(trial['lr']))
            for key in ('seed', 'alpha', 'rank', 'eta'):
                self.assertEqual(config[key], float(trial[key]))

    def test_validation(self):
        cfg = SENSITIVITY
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
        self.assertEqual(len({r['adapter'] for r in trials}), 28)
        self.assertEqual({(t['setting'], t['seed']) for t in trials}, set(group))
        frozen, = [r for r in trials if r['setting'] == 'reference' and int(r['seed']) == CHECKPOINT['C']['seed']]
        self.assertEqual(frozen['adapter'], CHECKPOINT['C']['adapter_sha256'])
        for original in read_csv(RESULTS / 'rq2/loss-validation-cases.csv'):
            for seed in seeds:
                current = group['reference', seed][original['position']]
                for metric in METRICS:
                    self.assertAlmostEqual(float(current[metric]), float(original[f'E5_{seed}_{metric}']), places=12)
        self.assertEqual(Counter(r['source'] for r in trials),dict(new=20,archived=8))
        self.assertEqual({r['setting'] for r in summary},set(expected))
        self.assertEqual(len(summary),14)
        for t in summary+trials:
            name = t['setting']
            self.assertEqual({k:float(t[k]) for k in cfg['reference']},expected[name])
            self.assertEqual(int(t['alpha']),cfg['alpha_per_rank']*int(t['rank']))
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
        self.assertEqual({r['contrast'] for r in tests}, {k + '-reference' for k in expected if k != 'reference'})
        self.assertEqual(len(tests), 13)
        self.check_holm(tests)
        for test in tests:
            key = test['contrast'].removesuffix('-reference')
            deltas = [mean(float(group[key,s][pos]['MAP@10'])-float(group['reference',s][pos]['MAP@10'])
                           for s in seeds) for pos in dev]
            self.check_pair(test,deltas,list(dev.values()),cfg)

    def test_query(self):
        cfg = INFERENCE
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
        for row in cases:
            self.assertIn(row['stage'], (*cfg['contrasts'], 'Max'))
            self.assertEqual(row['status'], costs[row['arm'], row['position']]['status'])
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
        self.assertAlmostEqual(mean(float(r['original_AP']) for r in audit),
                               CHECKPOINT['results']['test']['metrics']['MAP@10'], places=12)
        for r, original in zip(audit, read_csv(RESULTS / 'rq1/test-cases.csv'), strict=True):
            self.assertEqual(r['position'], original['position'])
            self.assertEqual(float(r['original_AP']), float(original['E5_AP']))
            self.assertEqual(r['status'], r['frozen_status'])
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

    def check_ratio(self, row, totals, repositories):
        left, right = totals[row['method']], totals[row['baseline']]
        self.assertEqual(len(left), int(row['n']))
        self.assertEqual(len(right), len(repositories))
        self.assertAlmostEqual(mean(left) / mean(right), float(row['ratio']), places=12)
        self.assertAlmostEqual(mean(left) - mean(right), float(row['seconds_delta']), places=12)
        if HAS_NUMPY:
            low, high = time_ratio_interval(left, right, repositories, **INFERENCE['statistics'])
            self.assertAlmostEqual(low, float(row['low']), places=12)
            self.assertAlmostEqual(high, float(row['high']), places=12)

    def test_online_timing(self):
        test = by_position('test')
        costs = rows('online-cases')
        orders = {str(r['position']): r['arms'] for r in schedule()['online']}
        self.assertEqual(len(costs),len(test)*2)
        self.assertEqual(len({(r['position'], r['arm']) for r in costs}), len(costs))
        self.assertEqual(Counter((r['arm'],r['order']) for r in costs),
                         {(a,o):647 for a in ('hypothesis','rewrite') for o in ('1','2')})
        for r in costs:
            self.assertEqual(r['repository'],test[r['position']])
            self.assertEqual(orders[r['position']][int(r['order'])-1], r['arm'])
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
        totals = {arm: [float(pairs[arm, p]['total']) for p in both] for arm in INFERENCE['arms']}
        self.check_ratio(ratio, totals, [test[p] for p in both])

    def test_matched_timing(self):
        plan = INFERENCE['capacity']
        test = by_position('test')
        cases = rows('matched-cases')
        passes = schedule()['matched']
        self.assertEqual(len(cases),plan['sample_size']*plan['passes']*len(plan['models']))
        inputs, groups = {}, defaultdict(dict)
        for r in cases:
            pos = r['position']
            trial = passes[int(r['trial']) - 1]
            self.assertEqual(trial['positions'][int(r['order']) - 1], int(pos))
            self.assertEqual(r['repository'],test[pos])
            self.assertEqual(int(r['joint_rows']),10)
            load = tuple(r[k] for k in ('workload','max_tokens','joint_tokens','max_rows','joint_rows'))
            self.assertEqual(inputs.setdefault(pos,load),load)
            self.assertAlmostEqual(float(r['max'])+float(r['joint']),float(r['both']))
            groups[r['method'],pos][r['trial']] = r
        self.assertEqual(len(inputs),plan['sample_size'])
        self.assertEqual({test[p] for p in inputs},set(test.values()))
        audit = read_json(evidence('matched-audit.json'))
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
        totals = {}
        for row in rows('matched-timing'):
            name,phase = row['method'],row['phase']
            values = [mean(float(r[phase]) for r in groups[name,p].values()) for p in inputs]
            self.check_time(row,values)
            if phase=='both':
                totals[name] = values
                self.assertEqual(float(row['peak_mib']),max(float(r['peak_mib']) for r in cases
                                                           if r['method']==name))
        for row in rows('matched-ratios'):
            self.check_ratio(row, totals, [test[p] for p in inputs])


if __name__ == '__main__':
    unittest.main()
