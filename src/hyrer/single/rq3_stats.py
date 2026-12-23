"""Extend both published RQ3 test families without repeating any original test."""
import csv
from math import isclose

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from .common import check
from .paired import OPTIONS, TestBank, holm
from .public import verify_family
from .rq3_queue import CACHE, PLAN

STATS = PLAN['statistics']


def signed_rows(rel):
    base = 'results/s2-supplement/' if rel.startswith('results/s2-supplement/') else 'results/blranker/'
    marker = base+'manifest.json'
    check(sha256_file(ROOT/marker)==PLAN['input_sha256'][marker],marker)
    key = rel.removeprefix(base) if 's2-supplement' in base else rel
    check(sha256_file(ROOT/rel)==read_json(ROOT/marker)['sha256'][key],rel)
    with (ROOT/rel).open(newline='',encoding='utf-8') as f:
        return list(csv.DictReader(f))


def extra_pairs(group):
    if group=='components':
        return [tuple(v) for v in STATS['components_add']]
    check(group=='objectives',group)
    pairs = []
    for stage,prefix in [('max_add','Max-'),('full_add','')]:
        for left,right in STATS[stage]:
            for variant in STATS['variants']:
                a = f'{prefix}{left}-{variant}'
                b = prefix+right if right=='0.6B' else f'{prefix}{right}-{variant}'
                pairs.append((a,b))
    return pairs


def extend(group, records, metrics):
    old_size,extra_size = {'components':(17,8),'objectives':(9,15)}[group]
    prior = signed_rows(STATS[group+'_extend'])
    additional = extra_pairs(group)
    check(len(prior)==old_size and len(additional)==extra_size and len(records)==1294 and
          OPTIONS==dict(seed=20261218,repetitions=20000),group)
    for row in prior:
        for key in ('n','wins','ties','losses'):
            row[key] = int(row[key])
        for key in ('delta_pp','low_pp','high_pp','p_raw'):
            row[key] = float(row[key])
    values = {name:v['MAP@10'] for name,v in metrics.items()}
    if group=='components':
        needed = {row[k] for row in prior for k in ('left','right')}
        by_name = {key:[] for key in needed}
        for rel in ('results/blranker/cases/test-metrics.csv','results/s2-supplement/cases.csv'):
            for row in signed_rows(rel):
                name = row['method']
                if name in needed:
                    r = records[len(by_name[name])]
                    check(r['position']==int(row['position']) and r['dataset_row']==int(row['dataset_row']),
                          (name,row['position']))
                    by_name[name].append(float(row['MAP@10']))
        for name,v in by_name.items():
            check(len(v)==len(records) and all(isclose(x,y,abs_tol=1e-12)
                  for x,y in zip(values.setdefault(name,v),v,strict=True)),name)
    verify_family(prior,values)
    bank = TestBank([r['repository'] for r in records],root=CACHE/'tests')
    added = []
    for left,right in additional:
        added.append(bank.compare(left,right,values))
    tests = holm(prior+added,STATS[group+'_family'])
    verify_family(tests,values)
    for t in added:
        print(group,t['left'],t['right'],t['delta_pp'],t['p_holm'],flush=True)
    return tests
