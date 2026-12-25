"""Check published tables, sample membership, metrics, W/T/L and Holm with Python's standard library."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median, quantiles

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'results/blranker'
MANIFEST = OUT/'manifest.json'
METRICS = ('MAP@10','MRR@10','Top1','Top5','Top10','Recall@10','Top50','Recall@50')
TOTAL = dict(train=600, validation=400, test=1294, ghrb=134)


def require(cond, message):
    if not cond:
        raise ValueError(str(message))


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-12,abs_tol=1e-12)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def csv_rows(name):
    with (OUT/name).open(newline='',encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def file_hash(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def sources():
    paths = list((ROOT/'data/splits').glob('*.json'))
    paths.extend((ROOT/'configs').glob('blranker*'))
    paths.append(ROOT/'configs/training-single-a.yaml')
    paths.extend(ROOT/'results'/p for p in (
        'rq1/external.csv','rq1/test-cases.csv','rq1/locagent.csv','rq1/locagent-test-cases.csv',
        'rq1/recovery/summary.csv','rq1/recovery/swe-cases.csv','rq1/recovery/ghrb-cases.csv',
        'rq2/routes.csv','rq2/routes-cases.csv','rq4/ghrb.csv','rq4/ghrb-cases.csv'))
    for name in ('audit','validation','cases','rq1','rq2','rq3','rq4'):
        paths.extend((OUT/name).glob('*.csv'))
        paths.append(OUT/name/'table.md')
    return {p.relative_to(ROOT).as_posix():file_hash(p) for p in sorted(paths, key=lambda p: p.relative_to(ROOT).as_posix())}


def check_inputs():
    plan = read(ROOT/'data/splits/protocol.json')
    swe = read(ROOT/plan['selection'])['samples']
    java = read(ROOT/'data/splits/ghrb.json')['samples']
    gold = {s:{} for s in TOTAL}
    for r in csv_rows('audit/identities.csv'):
        split = r['split']
        pos = int(r['position'])
        sample = (java if split == 'ghrb' else swe)[pos-1]
        require(all(r[k] == str(sample[k]) for k in ('position','dataset_row','repository','issue_id',
                'before_fix_sha','query_sha256','labels_sha256')), (split,pos))
        require(pos not in gold[split], 'Duplicate identifier')
        labels = json.loads(r['original_gold'])
        original = str(labels) if split=='ghrb' else json.dumps(labels)
        require(labels and hashlib.sha256(original.encode()).hexdigest() == r['labels_sha256'], pos)
        gold[split][pos] = set(labels)
    for split, n in TOTAL.items():
        expected = list(range(1,135)) if split == 'ghrb' else plan['positions'][split]
        require(len(gold[split]) == n and list(gold[split]) == expected, split)
    pairs = csv_rows('audit/pairs.csv')
    frequencies = Counter()
    squared = []
    for p in pairs:
        pos = int(p['position'])
        labels = gold['train'][pos]
        require(p['left'] in labels and p['right'] not in labels, p)
        for m in ('base','teacher'):
            require(close(float(p[m+'_pos'])-float(p[m+'_neg']),p[m+'_margin']), pos)
        squared.append((float(p['base_margin'])-float(p['teacher_margin']))**2)
        frequencies[pos] += 1
    require(len(pairs) == len({(p['position'],p['left'],p['right']) for p in pairs}), 'Duplicate pair')
    cases = csv_rows('audit/supervision-cases.csv')
    require([int(r['position']) for r in cases] == list(gold['train']), 'Training membership')
    for r in cases:
        n = int(r['pairs'])
        require(n == frequencies[int(r['position'])] ==
                min(12,int(r['positives'])*int(r['negatives'])), r['position'])
    rms = math.sqrt(math.fsum(squared)/len(squared))
    summary = {r['label']:r['value'] for r in csv_rows('audit/supervision.csv')}
    require(int(summary['文件对总数']) == len(pairs) and int(summary['有效报告']) == len(frequencies)
            and close(summary['σ（训练分差残差的 RMS）'],rms), 'Wrong pair scale or sample count')
    return gold, rms


def scores(order, paths, gold):
    require(sorted(order) == list(range(1, len(paths)+1)), 'Not a permutation of A')
    hits = [i for i, j in enumerate(order, 1) if paths[j-1] in gold]
    top = [h for h in hits if h <= 10]
    values = (math.fsum(j/rank for j, rank in enumerate(top, 1))/len(gold),
              1/top[0] if top else 0, int(1 in top), int(any(h <= 5 for h in top)),
              int(bool(top)), len(top)/len(gold), int(bool(hits)), len(hits)/len(gold))
    return hits, dict(zip(METRICS, values, strict=True))


def check_metrics(split, gold):
    groups = defaultdict(dict)
    sources_for_row = {}
    for row in csv_rows('cases/'+split+'-metrics.csv'):
        pos, name = int(row['position']), row['method']
        mode = name[:2] if name.startswith(('S0-','S1-')) else 'S3'
        ids = sources_for_row.setdefault((pos,mode),row['input_sha256'])
        require(ids == row['input_sha256'] and pos not in groups[name], (split,name,pos))
        require(int(row['dataset_row']) == pos-1 and row['status'] in ('ok','failed'),pos)
        hits = json.loads(row['hit_ranks'])
        total = len(gold[pos])
        require(sorted(set(hits)) == hits and all(1 <= hit <= 50 for hit in hits)
                and len(hits) <= total and (not hits or row['status'] == 'ok'), name)
        require((not hits and row['first_rank'] == row['first_path'] == '') or
                (hits and int(row['first_rank']) == hits[0] and row['first_path'] in gold[pos]), pos)
        top = [x for x in hits if x <= 10]
        expected = [math.fsum(j/r for j,r in enumerate(top,1))/total,1/top[0] if top else 0,
                    int(1 in hits),int(any(h<=5 for h in hits)),int(bool(top)),len(top)/total,
                    int(bool(hits)),len(hits)/total]
        require(all(close(row[k],v) for k,v in zip(METRICS,expected,strict=True)), (split,name,pos))
        groups[name][pos] = expected
    require(len(groups) == {'test':21,'ghrb':4,'validation':5}[split], 'Missing methods')
    require(all(list(group)==list(gold) for group in groups.values()), 'Report order')
    for pos in gold:
        for name in groups:
            if name in ('top3_mean','normalized_logsumexp'):
                continue
            base = name[:3]+'A' if name.startswith(('S0-','S1-')) else 'A'
            require(groups[name][pos][-2:] == groups[base][pos][-2:], (pos,name,'Top50'))
            if split=='test' and name in ('Max','M','NoJoint','NoPrior'):
                require(groups[name][pos][4:6] == groups['Full'][pos][4:6], (pos,name,'Top10'))
    if split == 'test':
        groups['E5-20261203'] = groups['Full']
        for arm in ('E1','E3','E5'):
            groups[arm+'-mean'] = {pos:[(a+b)/2 for a,b in zip(groups[arm+'-20261203'][pos],
                    groups[arm+'-20261204'][pos],strict=True)] for pos in gold}
        obj = csv_rows('rq3/objective-cases.csv')
        for pos,row in zip(gold,obj,strict=True):
            require(int(row['position']) == pos and all(close(groups[key][pos][0],v) for key,v in
                    row.items() if key not in ('position','dataset_row')), pos)
    return groups


def compare_cells(groups, path):
    for r in csv_rows(path):
        name = r['method']
        values = groups[name]
        for j,k in enumerate(METRICS):
            if k in r:
                require(close(r[k],math.fsum(v[j] for v in values.values())/len(values)),(path,name,k))


def verify_family(rows, values, repositories=None):
    ordered = sorted(rows, key=lambda r:float(r['p_raw']))
    previous = 0.
    for i,r in enumerate(ordered):
        raw = float(r['p_raw'])
        previous = min(1.,max(previous, raw*(len(rows)-i)))
        require(0 < raw <= 1 and close(previous,r['p_holm']) and int(r['tests'])==len(rows),
                r['family'])
        require(int(r['n']) == sum(int(r[k]) for k in ('wins','ties','losses')),r['family'])
        delta = [a-b for a,b in zip(values[r['left']],values[r['right']],strict=True)]
        if repositories is not None:
            scope = r['scope']
            delta = [v for v,p in zip(delta,repositories,strict=True) if (
                p != 'django/django' if scope == 'without-Django' else p == scope)]
        else:
            require(r['scope'] == 'all', r['scope'])
        require(len(delta) == int(r['n']) and close(100*math.fsum(delta)/len(delta),r['delta_pp'])
                and sum(v>1e-12 for v in delta)==int(r['wins'])
                and sum(v< -1e-12 for v in delta)==int(r['losses']),r['family'])


def check_comparisons(cohorts, gold):
    """SWE references for RQ1, RQ2 history and RQ4 projects share a single CSV."""
    external = {}
    for split, folder in [('test','rq1'),('ghrb','rq4')]:
        cases = csv_rows(folder+'/external-cases.csv')
        require([int(r['position']) for r in cases] == list(gold[split]), folder)
        for case in cases:
            pos = int(case['position'])
            require(all(close(case[k+'_AP'],cohorts[split][k][pos][0])
                        for k in ('A','Full')), (folder,pos))
        external[split] = cases
    for path in sorted(OUT.glob('rq*/paired*.csv')):
        rows = csv_rows(path.relative_to(OUT))
        by_project = path.stem == 'paired-projects'
        split = 'ghrb' if path.parent.name == 'rq4' and not by_project else 'test'
        values = {k:[s[0] for s in v.values()] for k,v in cohorts[split].items()}
        cases = external[split]
        repositories = None
        if by_project:
            repositories = [r['repository'] for r in cases]
            values['BLAgent'] = [float(r['BLAgent_original_AP']) for r in cases]
            values['LocAgent_post'] = [float(r['LocAgent_recovered_AP']) for r in cases]
            scopes = set(repositories) | {'without-Django'}
            expected = {(s,k) for s in scopes for k in ('A','BLAgent','LocAgent_post')}
            require(len(rows) == len(expected) and {(r['scope'],r['right']) for r in rows}
                    == expected, path)
        elif path.stem in ('paired-original','paired-recovered','paired-filtered','paired-history'):
            version = path.stem.split('-')[1]
            for ref in {row['right'] for row in rows}:
                key = ref+('_AP' if version == 'history' else '_'+version+'_AP')
                values[ref] = [float(r[key]) for r in cases]
        verify_family(rows, values, repositories)


def check_costs(positions):
    """Derive all comparable latency and GPU cost cells from per-request rows."""
    def check_seconds(result, values):
        upper = quantiles(values, n=20, method='inclusive')[-1]
        require(close(result['mean_s'],fmean(values)) and close(result['median_s'],median(values))
                and close(result['p95_s'],upper), ('Timing summary', result))

    methods = {'A','0.6B','4B','8B','Full'}
    stages = ('query','retrieval','max','joint','fusion')
    times = defaultdict(list)
    for r in csv_rows('rq4/timings.csv'):
        name = r['method']
        require(int(r['position'])-1 == int(r['dataset_row']) and r['status'] in ('ok','failed'), r)
        require(all(float(r[k]) >= 0 for k in stages) and float(r['other']) >= -1e-8
                and close(r['total'],math.fsum(float(r[k]) for k in (*stages,'other')))
                and close(r['scoring'],float(r['max'])+float(r['joint']))
                and (name != 'A' or float(r['scoring']) == float(r['fusion']) == 0)
                and int(r['reserved']) >= int(r['allocated']) > 0, r)
        times[name].append(r)
    require(times.keys() == methods and all([int(r['position']) for r in v] == list(positions)
            for v in times.values()), 'Online cohort')
    summaries = csv_rows('rq4/capacity.csv')
    capacity = {r['method']:r for r in summaries}
    require(len(summaries) == len(methods) and capacity.keys() == methods and
            len({r['device'] for r in summaries}) == 1, 'Missing capacity result or wrong GPU')
    for name,group in times.items():
        row = capacity[name]
        check_seconds(row,[float(r['total']) for r in group])
        require(int(row['success']) == sum(r['status']=='ok' for r in group)
                and int(row['success'])+int(row['failed']) == len(group)
                and close(row['scoring_s'],fmean(float(r['scoring']) for r in group))
                and all(close(row[k+'_GiB'],max(int(r[k]) for r in group)/2**30)
                        for k in ('allocated','reserved')), name)
    expected = {(m,s) for m in methods for s in (*stages,'total','scoring','other')}
    for r in csv_rows('rq4/stages.csv'):
        name, stage = r['method'],r['stage']
        expected.remove((name,stage))
        require(int(r['n']) == len(times[name]), (name,stage))
        check_seconds(r,[float(x[stage]) for x in times[name]])
    require(not expected, expected)
    latency, = csv_rows('rq4/latency.csv')
    differences = [float(x['total'])-float(y['total'])
                   for x,y in zip(times['Full'],times['A'],strict=True)]
    check_seconds(latency,differences)
    ratios = csv_rows('rq4/ratios.csv')
    require(len(ratios)==3 and {r['reference'] for r in ratios} == methods-{'A','Full'}, 'Ratios')
    for r in ratios:
        x, y = capacity['Full'], capacity[r['reference']]
        require(r['method']=='Full' and int(r['n'])==len(differences) and
                close(r['delta_pp'],100*(float(x['MAP@10'])-float(y['MAP@10']))), r)
        for metric, column in [('total','mean_s'),('scoring','scoring_s'),
                               ('allocated','allocated_GiB'),('reserved','reserved_GiB')]:
            require(close(r[metric+'_ratio'],float(x[column])/float(y[column])), (r,metric))


def check_results():
    gold,rms = check_inputs()
    cohorts = {split:check_metrics(split,gold[split]) for split in ('validation','test','ghrb')}
    for path in ('rq2/ranking.csv','rq3/aggregation.csv','rq3/prefix.csv','rq3/objectives.csv',
                 'rq3/evidence.csv','rq3/terms.csv','rq4/capacity.csv'):
        compare_cells(cohorts['test'],path)
    compare_cells(cohorts['ghrb'],'rq4/transfer.csv')
    compare_cells(cohorts['validation'],'validation/confirmation.csv')
    check_comparisons(cohorts, gold)
    check_costs(gold['test'])
    epochs = csv_rows('rq4/checkpoints.csv')
    expected = {(arm,str(seed),str(epoch)) for arm in ('E1','E3','E5')
                for seed in (20261203,20261204) for epoch in (1,2,3)}
    require({(r['arm'],r['seed'],r['epoch']) for r in epochs} == expected
            and len(epochs) == len({r['sha256'] for r in epochs}) == 18, 'Weights')
    for r in epochs:
        require((r['sigma']=='' if r['arm']=='E1' else close(r['sigma'],rms)),r['arm'])
    lock, = csv_rows('validation/lock.csv')
    primary = next(r for r in epochs if (r['arm'],r['seed'],r['epoch']) == ('E5','20261203','3'))
    require(lock['model'] == 'E5-20261203' and lock['epoch']=='3' and lock['trials']=='1'
            and lock['adapter_sha256']==primary['sha256'] and float(lock['joint_weight'])==.25
            and float(lock['prior_weight'])==4., 'Fixed checkpoint')
    print('Verified 2428 report identities, all pairs, 18 adapters, rank metrics, Holm tables and timings.')


def publish():
    check_results()
    manifest = {'protocol':'blranker-single-v1','sha256':sources()}
    temp = MANIFEST.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest,ensure_ascii=False,sort_keys=True,indent=2)+'\n', encoding='utf-8')
    temp.replace(MANIFEST)


def verify():
    require(read(MANIFEST)['sha256']==sources(), 'Archived result or input hash changed')
    check_results()


if __name__ == '__main__':
    verify()
