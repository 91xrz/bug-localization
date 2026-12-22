"""Standard-library check of all GHRB supplement rankings against the original labels."""
from collections import defaultdict
import csv
import hashlib
import json
import math
from statistics import fmean, median, quantiles

from hyrer.config import ROOT, read_json
from .ghrb_queue import CONFIG, PLAN, GROUP, EXTRA, checksum
from .public import METRICS, require, close, csv_rows, verify_family


OUT = ROOT/'results'/GROUP
METHODS = ('A', EXTRA[0], EXTRA[1], 'Full', EXTRA[2])
FILES = ('ranking.csv', 'paired.csv', 'first.csv', 'cost.csv', 'cases.csv',
         'file-rankings.csv', 'timings.csv', 'runs.csv', 'table.md')


def file_hashes():
    return {name: checksum(OUT/name) for name in FILES}


def rows(key):
    with (OUT/(key+'.csv')).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def scores(order, paths, gold):
    require(sorted(order) == list(range(1, len(paths)+1)), 'Not a permutation of A')
    hits = [i for i, j in enumerate(order, 1) if paths[j-1] in gold]
    top = [h for h in hits if h <= 10]
    values = (math.fsum(j/rank for j, rank in enumerate(top, 1))/len(gold),
              1/top[0] if top else 0, int(1 in top), int(any(h <= 5 for h in top)),
              int(bool(top)), len(top)/len(gold), int(bool(hits)), len(hits)/len(gold))
    return hits, dict(zip(METRICS, values, strict=True))


def accuracy():
    refs = read_json(ROOT/'data/splits/ghrb.json')['samples']
    original = {(int(r['position']), r['method']):r for r in csv_rows('cases/ghrb-metrics.csv')
                if r['method'] in ('A', 'Full')}
    labels = {int(r['position']): json.loads(r['original_gold'])
              for r in csv_rows('audit/identities.csv') if r['split'] == 'ghrb'}
    cases = rows('cases')
    by_key = {(int(r['position']), r['method']):r for r in cases}
    require(len(by_key) == len(cases) == 134*len(METHODS) and len(refs) == len(labels) == 134,
            'Unexpected report or method count')
    metrics = defaultdict(list)
    for ref, record in zip(refs, rows('file-rankings'), strict=True):
        pos = ref['position']
        require(all(str(ref[k]) == record[k] for k in ('position','dataset_row','repository',
                    'issue_id','before_fix_sha')), pos)
        require(hashlib.sha256(str(labels[pos]).encode()).hexdigest()==ref['labels_sha256'], pos)
        paths = json.loads(record['A'])
        require(0 < len(paths) == len(set(paths)) <= 50, pos)
        for model in METHODS:
            order = list(range(1,len(paths)+1)) if model == 'A' else json.loads(record[model])
            hits, values = scores(order, paths, set(labels[pos]))
            row = by_key[pos,model]
            first = paths[order[hits[0]-1]-1] if hits else ''
            require(row['input_sha256']==record['input_sha256']==original[pos,'A']['input_sha256']
                    and int(row['dataset_row'])==ref['dataset_row'] and row['status']=='ok'
                    and row['first_path']==first and row['first_rank']==(str(hits[0]) if hits else '')
                    and json.loads(row['hit_ranks'])==hits and all(close(row[k],values[k]) for k in METRICS),
                    (pos,model))
            if model in ('A','Full'):
                require(row==original[pos,model], ('Original results changed',pos,model))
            metrics[model].append(values)
    for model, summary in zip(METHODS, rows('ranking'), strict=True):
        group = metrics[model]
        require(summary['method']==model and int(summary['n'])==len(group)==134
                and int(summary['failed_by_seed'])==0
                and int(summary['top1_count'])==sum(r['Top1'] for r in group)
                and all(close(summary[k],fmean(r[k] for r in group)) for k in METRICS), model)
    return metrics


def comparisons(metrics):
    pairs = rows('paired')
    require([[r['left'],r['right']] for r in pairs] == PLAN['contrasts']
            and all(r['family']==PLAN['family'] and float(r['low_pp'])<=float(r['high_pp'])
                    for r in pairs), 'Statistical family')
    verify_family(pairs, {m:[x['MAP@10'] for x in values] for m,values in metrics.items()})
    for (l,r), counts in zip(PLAN['contrasts'],rows('first'),strict=True):
        diffs = [x['Top1']-y['Top1'] for x,y in zip(metrics[l],metrics[r],strict=True)]
        require((l,r)==(counts['left'],counts['right']) and int(counts['gained'])==diffs.count(1)
                and int(counts['lost'])==diffs.count(-1) and int(counts['net'])==sum(diffs), (l,r))


def costs():
    by_model = defaultdict(list)
    for row in rows('timings'):
        total = float(row['total'])
        require(float(row['query']) == float(row['retrieval']) == 0
                and close(row['scoring'],float(row['max'])+float(row['joint']))
                and close(total,float(row['scoring'])+float(row['fusion'])+float(row['other']))
                and total > 0 and int(row['reserved']) >= int(row['allocated']) > 0, row['position'])
        by_model[row['method']].append(row)
    require(set(by_model) == set(METHODS[1:]), 'Missing timings')
    for method, run, cost in zip(METHODS[1:], rows('runs'), rows('cost'), strict=True):
        group = by_model[method]
        totals = [float(row['total']) for row in group]
        require([int(row['position']) for row in group]==list(range(1,135))
                and [int(row['dataset_row']) for row in group]==list(range(134))
                and run['method']==cost['method']==method
                and int(run['success'])==int(cost['success'])==134
                and int(run['failed'])==int(cost['failed'])==0
                and close(cost['mean_s'],fmean(totals)) and close(cost['median_s'],median(totals))
                and close(cost['p95_s'],quantiles(totals,n=100,method='inclusive')[94]), method)
        for k, stage in [('max_mean','max'),('joint_mean','joint'),('score_mean','scoring')]:
            require(close(cost[k],fmean(float(t[stage]) for t in group)), (method,k))
        for k in ('allocated','reserved'):
            require(close(cost[k+'_GiB'],max(int(t[k]) for t in group)/2**30), (method,k))


def verify():
    manifest = read_json(OUT/'manifest.json')
    require(manifest==dict(plan=checksum(CONFIG),sha256=file_hashes()),'Changed supplement or configuration')
    old = ROOT/'results/blranker/manifest.json'
    require(checksum(old)==PLAN['input_sha256']['results/blranker/manifest.json'], 'Original manifest')
    source = read_json(old)['sha256']
    for rel in ('data/splits/ghrb.json','results/blranker/cases/ghrb-metrics.csv',
                'results/blranker/audit/identities.csv'):
        require(checksum(ROOT/rel)==source[rel], rel)
    comparisons(accuracy())
    costs()
    print('Verified 134 GHRB reports, 670 rankings, all metrics, five paired comparisons and 536 timings.')


if __name__ == '__main__':
    verify()
