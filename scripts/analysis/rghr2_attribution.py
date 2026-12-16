"""Decompose the already observed ABC delta. Never substitute scores between methods."""
from collections import Counter
import csv
import importlib.util
import io
from pathlib import Path

from rghr2_inference import (OUT, ROOT, DEST, DEV_C, SEEDS, check, read, save, sha, protocol,
                             predictions, measures, rg, EXTERNAL)
from rghr2_data import seal
from rghr_statistics import BUNDLE

ENTRY=BUNDLE/'code/scripts/experiments/run_frozen_distilled_baseline.py'
spec=importlib.util.spec_from_file_location('rghr2_audit_runtime',ENTRY)
rt=importlib.util.module_from_spec(spec)
spec.loader.exec_module(rt)


def observation(split, m, arm, pred):
    filename=f"{m['position']:04d}.json"
    if split in EXTERNAL:
        case=rg.sealed(OUT/'external_c'/split/arm/filename)
        check(case['lineage']['upstream']==sha(OUT/'rankings/trace1'/split/filename),'External case changed')
        prior=pred[arm]['prior']
    else:
        source, run=DEV_C[arm]
        case=rg.sealed(source/'rerank'/run/arm/split/'cases'/filename)
        check(case['position']==m['position'] and case['AB']==pred[arm]['AB'],'C rows')
        prior=case['prior']
    out={}
    for seed in SEEDS:
        v=case['seeds'][seed]
        check(v['status']=='ok','Trace failure explicitly before using this attribution')
        order,raw=rt.aggregate_max(pred[arm]['AB'],v['chunk_scores'])
        joint={z['file_path']:z['score'] for z in v['joint_scores']}
        check(order==v['Max'] and rt.fuse(order,raw,joint,prior)==v['ABC'],'ABC recomputation')
        head=order[:10]
        out[seed]=dict(abc=v['ABC'],head=head,plain=[(p,raw[p],joint[p]) for p in head],prior=prior)
    return out


def main():
    lock=protocol()
    data={}
    table=[['数据','方法','参照','情形','报告种子数','AP变化数','对总MAP差的贡献','AB集合变化报告数']]
    for split in ('validation','lca','bb'):
        meta,preds,gold=predictions(split,'trace1')
        ref=read(DEST/('external_c.json' if split in EXTERNAL else 'development_c.json'))['reports'][split]['paired']
        pairs=[k[:-4].split('-') for k in ref]
        cases=[{a:observation(split,m,a,pred) for a in {v for pair in pairs for v in pair}}
               for m,pred in zip(meta,preds)]
        results={}
        for name,base in pairs:
            counts,changed,contribution=Counter(),Counter(),Counter()
            details=[]
            for m,pred,g,c in zip(meta,preds,gold,cases,strict=True):
                ab_changed=set(pred[name]['AB'])!=set(pred[base]['AB'])
                counts['changed_ab']+=ab_changed
                for s in SEEDS:
                    a,b=c[base][s],c[name][s]
                    if set(a['head'])!=set(b['head']):
                        kind='head_set'
                    elif a['head']!=b['head']:
                        kind='head_order'
                    elif a['plain']!=b['plain']:
                        kind='same_head_changed_logits'
                    else:
                        kind='same_head_same_logits'
                        if all(a['prior'][p]==b['prior'][p] for p in a['head']):
                            check(a['abc'][:10]==b['abc'][:10],'Unexpected change in prior-only group')
                    d=measures(b['abc'],g)[0]-measures(a['abc'],g)[0]
                    counts[kind]+=1
                    contribution[kind]+=d/(len(cases)*len(SEEDS))
                    if abs(d)>1e-12:
                        changed[kind]+=1
                        details.append(dict(position=m['position'],repository=m['repository'],issue=m['issue_id'],
                            seed=s,group=kind,delta=d,changed_ab=ab_changed,gold=sorted(g),
                            before=a['abc'][:10],after=b['abc'][:10],
                            weights={p:[a['prior'].get(p),b['prior'].get(p)] for p in sorted(set(a['head']+b['head']))}))
            key=name+'-'+base
            check(abs(sum(contribution.values())-ref[key+'-ABC']['delta'])<1e-12,'Attribution mismatch')
            for group,x in sorted(contribution.items()):
                table.append([split,name,base,group,counts[group],changed[group],x,counts['changed_ab']])
            results[key]=dict(counts=dict(counts),changed=dict(changed),contribution=dict(contribution),details=details)
            if key in ('Trace-B0','P90_Trace-P90_Edge','P90_Trace-P90'):
                print(split,key,counts['changed_ab'],dict(changed),{k:round(x,7) for k,x in contribution.items()})
        data[split]=results
    save(DEST/'attribution.json',data)
    buf=io.StringIO()
    csv.writer(buf,lineterminator='\n').writerows(table)
    seal(ROOT/'docs/rghr/v2/attribution.csv',buf.getvalue().encode('utf-8-sig'))


if __name__=='__main__':
    main()
