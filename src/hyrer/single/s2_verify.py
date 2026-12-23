"""Recompute S2 metrics from the published file order and the original SWE labels on CPU."""
import csv
from hashlib import sha256
import json
from statistics import fmean, median, quantiles

from .public import (ROOT, METRICS, MANIFEST, check_metrics, close, csv_rows, file_hash,
                     read, require, scores, verify_family)

CONFIG = ROOT/'configs/s2-supplement.json'
PLAN = read(CONFIG)
OUT = ROOT/'results'/PLAN['name']
FILES = ('prefix.csv', 'adjacent.csv', 'paired.csv', 'first.csv', 'cases.csv', 'file-rankings.csv', 'overlap.csv',
         'inputs.csv', 'timings.csv', 'runs.csv', 'cost.csv', 'paired-cases.csv', 'table.md')
MODES = ('S0', 'S1', 'S2', 'S3')


def methods(mode):
    return tuple(('' if mode == 'S3' else mode+'-')+m for m in ('A','Full'))


def manifest():
    return dict(plan=file_hash(CONFIG), sha256={name:file_hash(OUT/name) for name in FILES})


def rows(key):
    with (OUT/(key+'.csv')).open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def original():
    require(file_hash(MANIFEST) == PLAN['input_sha256']['results/blranker/manifest.json'], MANIFEST)
    source = read(MANIFEST)['sha256']
    for rel in ('data/splits/protocol.json','data/splits/swe_full.json','results/blranker/audit/identities.csv',
                'results/blranker/cases/test-metrics.csv','results/blranker/rq3/paired-components.csv',
                'results/blranker/rq3/prefix.csv','results/blranker/rq3/objective-cases.csv',
                'results/blranker/audit/retrieval.csv'):
        require(file_hash(ROOT/rel) == source[rel], rel)
    positions = read(ROOT/'data/splits/protocol.json')['positions']['test']
    samples = read(ROOT/'data/splits/swe_full.json')['samples']
    identities = [r for r in csv_rows('audit/identities.csv') if r['split']=='test']
    gold = {}
    for pos, row in zip(positions, identities, strict=True):
        ref = samples[pos-1]
        labels = json.loads(row['original_gold'])
        require(all(row[k] == str(v) for k,v in ref.items()) and
                sha256(json.dumps(labels).encode()).hexdigest()==ref['labels_sha256'],pos)
        gold[pos] = set(labels)
    require(len(gold) == PLAN['reports'] == 1294, 'SWE membership')
    return identities, gold, check_metrics('test', gold)


def accuracy(identities, gold, groups):
    cases = rows('cases')
    lookup = {(int(r['position']), r['method']):r for r in cases}
    require(len(cases) == len(lookup) == len(gold)*2, 'S2 method count')
    for model in methods('S2'):
        groups[model] = {}
    for ref, item in zip(identities, rows('file-rankings'), strict=True):
        pos = int(ref['position'])
        require(all(item[k]==ref[k] for k in ('position','dataset_row','repository','issue_id',
                                              'before_fix_sha','labels_sha256')), pos)
        paths = json.loads(item['A'])
        require(0 < len(paths) == len(set(paths)) <= 50, pos)
        for method in methods('S2'):
            order = range(1,len(paths)+1) if method=='S2-A' else json.loads(item['Full'])
            hits, values = scores(order, paths, gold[pos])
            r = lookup[pos,method]
            require(r['dataset_row']==ref['dataset_row'] and r['status']=='ok' and
                    r['input_sha256']==item['input_sha256'] and json.loads(r['hit_ranks'])==hits and
                    r['first_rank']==(str(hits[0]) if hits else '') and
                    r['first_path']==(paths[order[hits[0]-1]-1] if hits else '') and
                    all(close(r[k],values[k]) for k in METRICS), (method,pos))
            groups[method][pos] = list(values.values())
    pairs = [(m,name) for m in MODES for name in methods(m)]
    for (mode,name),row in zip(pairs, rows('prefix'), strict=True):
        require((row['mode'],row['method'])==(mode,name) and int(row['n'])==len(gold)
                and int(row['failed_by_seed'])==0 and all(
                    close(row[k],fmean(v[i] for v in groups[name].values()))
                    for i,k in enumerate(METRICS)), name)
    published = {(int(r['position']),r['method']):r for r in csv_rows('cases/test-metrics.csv')}
    for ref,row in zip(identities,rows('paired-cases'),strict=True):
        pos = int(ref['position'])
        require(all(row[k]==ref[k] for k in ('position','dataset_row','repository','issue_id')),pos)
        for mode,name in pairs:
            source = lookup if mode=='S2' else published
            prefix = mode+'_'+name.split('-')[-1]
            require(row[prefix+'_rank']==source[pos,name]['first_rank'] and
                    close(row[prefix+'_AP@10'],groups[name][pos][0]),(pos,name))


def comparisons(groups):
    tests = rows('paired')
    prior = csv_rows('rq3/paired-components.csv')
    plan = PLAN['analysis']
    require(len(tests)==17 and len(prior)==13 and all(
        r['family']==plan['family'] and float(r['low_pp'])<=float(r['high_pp']) for r in tests)
        and [[r['left'],r['right']] for r in tests[13:]]==plan['add'], 'Unexpected test family')
    for before,after in zip(prior, tests[:13], strict=True):
        require(all(before[k]==after[k] for k in before if k not in ('family','tests','p_holm')),
                ('Original raw test changed',before['test_id']))
    verify_family(tests, {name:[r[0] for r in items.values()] for name,items in groups.items()})
    by_pair = {(r['left'],r['right']):r for r in tests}
    for i,(mode,row) in enumerate(zip(MODES,rows('adjacent'),strict=True)):
        prev = MODES[i-1] if i else ''
        require(row['mode']==mode and row['reference']==prev and int(row['n'])==1294,mode)
        for j,kind in enumerate(('A','Full')):
            name = methods(mode)[j]
            for metric in (('MAP@10','Top1','Top50','Recall@50') if j==0 else ('MAP@10','Top1','Recall@10')):
                require(close(row[kind+'_'+metric],fmean(v[METRICS.index(metric)] for v in groups[name].values())),
                        (mode,kind,metric))
            test = by_pair[name,methods(prev)[j]] if i else {}
            require(all(row[kind+'_'+k]==test.get(k,'') for k in ('delta_pp','p_holm')),name)
    for (left,right),r in zip(plan['add'], rows('first'), strict=True):
        delta = [v[2]-groups[right][pos][2] for pos,v in groups[left].items()]
        require((left,right)==(r['left'],r['right']) and int(r['gained'])==delta.count(1)
                and int(r['lost'])==delta.count(-1) and int(r['net'])==sum(delta), (left,right))


def audits(identities):
    profiles = rows('inputs')
    historical = {r['mode']:r for r in csv_rows('audit/retrieval.csv') if r['split']=='test'}
    for mode,r in zip(MODES,profiles,strict=True):
        require(r['mode']==mode and r['partition']==profiles[0]['partition'] and
                int(r['n'])==len(identities) and float(r['max_abs_error'])<1e-12 and
                all(r[k]==historical['S3'][k] for k in ('files','chunks','candidates','short','empty')),mode)
        if mode in historical:
            require(r['cohort_sha256']==historical[mode]['cohort_sha256'] and
                    r['evidence']==historical[mode]['evidence'],mode)
    times = rows('timings')
    for ref,t in zip(identities,times,strict=True):
        require(t['position']==ref['position'] and t['dataset_row']==ref['dataset_row']
                and float(t['query'])==float(t['retrieval'])==0 and float(t['total'])>0
                and close(float(t['max'])+float(t['joint']),t['scoring'])
                and int(t['reserved'])>=int(t['allocated'])>0,ref['position'])
    cost, = rows('cost')
    seconds = [float(t['total']) for t in times]
    require(int(cost['success'])==len(times) and int(cost['failed'])==0 and
            close(cost['mean_s'],fmean(seconds)) and close(cost['median_s'],median(seconds)) and
            close(cost['p95_s'],quantiles(seconds,n=100,method='inclusive')[94]), 'S2 cost')


def verify():
    require(read(OUT/'manifest.json') == manifest(), 'Changed S2 plan or table')
    identities, gold, groups = original()
    accuracy(identities, gold, groups)
    comparisons(groups)
    audits(identities)
    print('Verified 1,294 SWE reports, 2,588 S2 rankings, all eight summaries, '
          '17 paired comparisons and 1,294 reranking timings.')


if __name__ == '__main__':
    verify()
