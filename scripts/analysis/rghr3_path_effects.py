"""Offline path-policy diagnostics. Nothing in this file is imported by a ranker."""
from collections import Counter
from pathlib import Path
import numpy as np

from rghr3_eval import (CFG, STATS, data, save, check, c_orders, contrast, holm, measures,
                        test_role, detailed, read, OUT, tag)
from rghr3_stats import joined, extra
from rghr_statistics import inference

CHAIN=('NoF','OutputUnion','DropBoth','ClipFullGraph','PostClip','UnionClip')


def path_only(split):
    rows,arms=data('exclusion',split)
    stages=['B','AB']
    if split=='validation':
        c_orders(rows,'exclusion',['B0','P90','NoF'])
        stages.append('ABC')
    results={}
    for s in stages:
        for row in rows:
            for name in ('NoF','P90','B0'):
                row[name+'_last']={s:[[p for p in order if not test_role(p)] for order in row[name][s]]}
            if s=='AB':
                check(row['NoF_last'][s]==row['OutputOnly'][s],'Terminal control')
        table=detailed(rows,['B0','P90','NoF','NoF_last','P90_last','B0_last'],s)
        pairs=[('NoF_last','NoF'),('B0_last','B0'),('NoF_last','B0_last'),('NoF_last','P90_last')]
        tests={a+'-'+b:extra(contrast(rows,b,a,s,CFG)) for a,b in pairs}
        holm(list(tests.values()))
        results[s]=dict(methods=table,paired=tests)
        print(split,s,'terminal removal',[(m,round(v['means']['MAP@10'],6)) for m,v in table.items()])
    return results


def chain(split):
    rows=joined(split)
    reports=[]
    for r in rows:
        ap=[measures(r[k]['AB'][0],r['gold'])[0] for k in CHAIN]
        deltas=np.diff(ap)
        check(abs(sum(deltas)-(ap[-1]-ap[0]))<1e-12,'Non-additive decomposition')
        current=read(OUT/'rankings/support/swe'/(tag(r)+'.json'))['witness']
        core={t['file'] for t in current['trace'] if t['core']}
        bpath=r['UnionClip']['B'][0]
        apair=r['UnionClip']['AB'][0]
        new=set(bpath)-core
        positive=new&r['gold']
        history=r['NoF']['AB'][0]
        reports.append(dict(position=r['position'],repository=r['repository'],issue_id=r['issue_id'],
            ap=ap,deltas=deltas.tolist(),filled=len(new),new_correct=len(positive),
            at10=len(positive&set(apair[:10])),at50=len(positive&set(apair)),
            new_at50=len((positive&set(apair))-set(history)),n_tests_b=50-current['core'] if len(r['NoF']['B'][0])==50 else
                sum(map(test_role,r['NoF']['B'][0])),n_tests_ab10=sum(map(test_role,history[:10])),
            old=history[:10],after=apair[:10],gold=sorted(r['gold'])))
    effects={}
    vals=np.array([r['deltas'] for r in reports])
    for j in range(1,len(CHAIN)):
        effects[CHAIN[j]+'-'+CHAIN[j-1]]=extra(inference(vals[:,j-1], [r['repository'] for r in rows],
                                                        seed=CFG['seed'],repetitions=CFG['repetitions']))
    holm(list(effects.values()))
    def group(sub):
        if not sub:return {'n':0}
        return dict(n=len(sub),difference=float(np.mean([r['ap'][-1]-r['ap'][0] for r in sub])),
                    steps=np.mean([r['deltas'] for r in sub],axis=0).tolist())
    groups={k:group([r for r in reports if pred(r)]) for k,pred in {
        'no_test_in_NoF_AB10':lambda r:not r['n_tests_ab10'], 'test_in_NoF_AB10':lambda r:bool(r['n_tests_ab10']),
        'few_tests_B50':lambda r:r['n_tests_b']<15,'15_to_29_tests_B50':lambda r:15<=r['n_tests_b']<30,
        'many_tests_B50':lambda r:r['n_tests_b']>=30}.items()}
    counts={k:sum(r[k] for r in reports) for k in ('filled','new_correct','at10','at50','new_at50')}
    print(split,'steps pp',np.round(vals.mean(axis=0)*100,4).tolist(),'replacement',counts)
    return dict(chain=CHAIN,rows=reports,groups=groups,counts=counts,effects=effects)


if __name__=='__main__':
    results={}
    for split in ('train','validation'):
        results[split]=dict(terminal=path_only(split),chain=chain(split))
    save(STATS/'path_effects.json',results)
