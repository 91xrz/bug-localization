"""Descriptive decomposition of the fixed comparison. No alternate test predictions."""
from pathlib import Path
from collections import Counter
import argparse
import sys
import hashlib
import json
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from bug_localization.rghr import test_role as role
from bug_localization.bm25 import ranking_metrics
from rghr_statistics import ROOT,RUN,BUNDLE,read,ranking,dump,abc_record


def analyze(split, use_c):
    test=split=='test'
    run='confirm1' if test else 'controlled1'
    if test:
        lock=read(RUN/'freeze.json')
        if lock['run']!=run or lock['method']!='NoF' or lock['test_sha256']!=hashlib.sha256((RUN/'test.json').read_bytes()).hexdigest():
            raise ValueError('Lock mismatch')
    if use_c:
        for folder in ('frozen/B0',run+'/NoF'):
            if read(RUN/f'rerank/{folder}/{split}/audit.json')['status']!='passed':
                raise ValueError('Missing audit')
    labels={r['position']:r for r in read(BUNDLE/f'splits/{split}.json')}
    rows=[]
    for m in read(RUN/f'{split}.json'):
        n=m['position']
        g=set(labels[n]['gold'])
        if any(labels[n][k]!=m[k] for k in ('repository','issue_id','dataset_row','before_fix_sha')):
            raise ValueError('Incorrect pairing')
        fname=f'{n:04d}.json'
        item=ranking(RUN/f'rankings/{run}/{fname}',m)
        orders=item['methods']
        original=orders['B0']['B']
        if set(original)!=set(orders['NoF']['B']):
            raise ValueError('Unexpected change in B50 membership')
        row={'position':n,'gold':len(g),'test_gold':sum(map(role,g)),
             'seed_test':role(original[0]) if original else None,
             'ab_seed_test':role(orders['B0']['AB'][0]) if original else None}
        for method in ('B0','NoF'):
            stages={'B':[orders[method]['B']],'AB':[orders[method]['AB']]}
            if use_c:
                label='frozen' if method=='B0' else run
                stages['ABC']=abc_record(RUN/f'rerank/{label}/{method}/{split}/cases/{fname}',m,label,method,split)
            for stage,seqs in stages.items():
                key=method+'_'+stage
                row[key]=float(np.mean([ranking_metrics(s,g,10)['average_precision_at_k'] for s in seqs]))
                row[key+'_tests10']=float(np.mean([sum(map(role,s[:10])) for s in seqs]))
        rows.append(row)
    if len(rows)!=len(labels):
        raise ValueError('Incomplete split')
    out={'reports':len(rows),'labels':sum(x['gold'] for x in rows),
         'labels_test':sum(x['test_gold'] for x in rows),'groups':{}}
    for attribute in ('seed_test','ab_seed_test'):
        for state,description in [(True,'test'),(False,'other'),(None,'failed')]:
            group=[row for row in rows if row[attribute] is state]
            if not group:
                continue
            results={'n':len(group)}
            for stage in stages:
                delta=[r['NoF_'+stage]-r['B0_'+stage] for r in group]
                results[stage]={'delta':sum(delta)/len(delta),'contribution':sum(delta)/len(rows),
                                'wins':sum(x>1e-12 for x in delta),'losses':sum(x< -1e-12 for x in delta),
                                'top10_counts':{method:sum(r[method+'_'+stage+'_tests10'] for r in group)
                                                for method in ('B0','NoF')}}
            out['groups'][attribute+'_'+description]=results
    dump(RUN/'stats/role_groups'/(split+('_full' if use_c else '_retrieval')+'.json'),out)
    print(split,len(rows),out['labels_test'],out['labels'])
    for name,group in out['groups'].items():
        print(name,group['n'],*[round(group[s]['delta'],6) for s in stages])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['train','validation','test'])
    ap.add_argument('--abc',action='store_true')
    args=ap.parse_args()
    analyze(args.split,args.abc)
