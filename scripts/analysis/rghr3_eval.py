"""Outcome-only analysis. Evaluate all reports, including short pools. No SWE test entrypoint."""
import argparse
from collections import Counter
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'experiments'))
from rghr3_data import (CFG, OLD, OUT, ROOT, INTERNAL, checked_rank, check, sha, save, read, tag, verify)
from rghr2_metrics import labels, manifest
from rghr_statistics import (METRICS, SEEDS, IDENTITY, measures, vector, holm, contrast, checked)
from bug_localization.rghr import test_role
import rghr_rerank as rg

V3=OUT
STATS=V3/'stats'


def data(run,split,external=False):
    check(run.isidentifier(), 'Bad run')
    if external:
        check(split in ('bb','lca'),'External cohort')
        cohort=manifest(split)
    else:
        check(split in INTERNAL,'Forbidden split')
        cohort=verify()[split]
    folders=V3/'rankings'/run/(split if external else 'swe')
    rows=[]
    stages=None
    for m in cohort:
        path=folders/(tag(m)+'.json')
        x=checked_rank(path)
        check(x['meta']==m and x['status']=='ok','Missing scores')
        arms=x['methods']
        if stages is None:
            stages=list(arms)
        check(stages==list(arms),'Incomplete run')
        for name,v in arms.items():
            check(all(len(v[s])==len(set(v[s]))<=50 for s in ('B','AB')) and
                  set(v['prior'])==set(v['AB']),'Duplicated path')
            if name in ('FilterB','FilterBoth','ImplGraph','RemoveAll','PlainB','PlainBoth','TailFill'):
                check(not any(map(test_role,v['B'])) and len(v['B'])==min(50,x['eligible_count']),'B membership')
            if name in ('FilterBoth','ImplGraph','RemoveAll','PlainBoth','TailFill'):
                check(not any(map(test_role,v['AB'])) and len(v['AB'])==len(v['B']),'AB membership')
        rows.append({**{k:m[k] for k in IDENTITY}, 'eligible_count':x['eligible_count'],
                     'ranking_sha':sha(path),'seconds':x['seconds'],
                     'linked':x.get('witness',{}).get('linked'),
                     **{k:{s:[v[s]] for s in ('B','AB')} for k,v in arms.items()}})
    for r,g in zip(rows,labels(split,cohort),strict=True):
        check(len(g)>0,'Empty truth')
        r['gold']=g
    return rows,stages


def c_orders(rows,run,names):
    info={}
    for name in names:
        if name in ('B0','NoF','P90'):
            source=OLD/'rerank'/('frozen' if name=='B0' else 'controlled1')/name/'validation'
            audit='audit.json'
        else:
            source=V3/'rerank'/run/name/'validation'
            audit='summary.audit.json'
        receipt=rg.sealed(source/audit)
        summary=rg.sealed(source/'summary.json')
        check(receipt['status']=='passed' and receipt['summary_sha256']==sha(source/'summary.json') and
              receipt['reports']==summary['reports']==len(rows)==400,'Partial audit')
        digests=[]
        for r in rows:
            row=rg.sealed(source/'cases'/(tag(r)+'.json'))
            digests.append(rg.digest(row))
            check(all(row[k]==r[k] for k in IDENTITY) and row['AB']==r[name]['AB'][0] and
                  row['lineage']['method']==name and row['lineage']['split']=='validation','C case')
            if name not in ('B0','NoF','P90'):
                check(row['lineage']['upstream_sha256']==r['ranking_sha'],'Changed retrieval input')
            check(set(row['seeds'])==set(SEEDS),'Missing seed')
            ranks=[checked(row['seeds'][s]['ABC'],row['seeds'][s]['status']) for s in SEEDS]
            check(all(not x or set(x)==set(row['AB']) for x in ranks),'C changed candidate membership')
            r[name]['ABC']=ranks
        check(rg.digest(digests)==summary['case_set_sha256'],'C summary case set')
        info[name]=dict(metrics=summary['metrics'],cost=summary['cost'],failed=summary['failed'],
                        summary=sha(source/'summary.json'))
    return info


def detailed(rows,names,stage,ref='NoF'):
    repos=np.array([r['repository'] for r in rows])
    results={}
    for name in [ref]+[x for x in names if x!=ref]:
        ranks=[r[name][stage] for r in rows]
        v=np.asarray([[measures(order,r['gold']) for order in rr] for r,rr in zip(rows,ranks)]).mean(axis=1)
        if name==ref: base=v
        d=v-base
        ap=d[:,0]
        projects={str(p):float(ap[repos==p].mean()) for p in sorted(set(repos))}
        counts=Counter()
        for r,orders in zip(rows,ranks):
            for a,b in zip(r[ref][stage],orders,strict=True):
                w=1./len(orders)
                counts.update(files=len(b)*w,short=(len(b)<50)*w,test_files=sum(map(test_role,b))*w)
                for k in (10,50):
                    new,old=set(b[:k]),set(a[:k])
                    counts['added_'+str(k)]+=w*len(new-old)
                    counts['lost_'+str(k)]+=w*len(old-new)
                    counts['gold_added_'+str(k)]+=w*len((new-old)&r['gold'])
                    counts['gold_lost_'+str(k)]+=w*len((old-new)&r['gold'])
                counts.update(correct_top1=w*(not bool(set(a[:1]) & r['gold']) and bool(set(b[:1]) & r['gold'])),
                              broken_top1=w*(bool(set(a[:1]) & r['gold']) and not bool(set(b[:1]) & r['gold'])))
        results[name]=dict(means=vector(v.mean(axis=0)),delta=vector(d.mean(axis=0)),counts=dict(counts),
              wins=int((ap>1e-12).sum()),losses=int((ap< -1e-12).sum()),ties=int((abs(ap)<=1e-12).sum()),
              changed=sum(x!=r[ref][stage] for r,x in zip(rows,ranks)),projects=projects,
              macro=float(np.mean(list(projects.values()))),values=v.tolist())
    return results


def evaluation(run,split,abc=None,external=False):
    rows,arms=data(run,split,external)
    results={}
    if abc:
        check(split=='validation','C scope')
        names=['B0','P90','NoF']+list(abc)
        info=c_orders(rows,run,names)
        results['ABC']=detailed(rows,names,'ABC')
        check(all(all(abs(results['ABC'][k]['means'][t]-v)<1e-12 for t,v in rec['metrics'].items())
                  for k,rec in info.items()),'Recomputed C mismatch')
        suffix='_abc_'+'_'.join(abc)
    else:
        info={}
        for stage in ('B','AB'):
            results[stage]=detailed(rows,arms,stage)
        suffix=''
    print(split,run,'B MAP or C MAP / AB MAP or C MAP / R50 / delta pp / W L / macro pp / added & lost gold@50')
    for name,stats in results['ABC' if abc else 'AB'].items():
        print('%-19s %.6f %.6f %.6f %+7.3f %3d %3d %+7.3f %4d %4d'%(name,
             results['ABC' if abc else 'B'][name]['means']['MAP@10'],stats['means']['MAP@10'],
             stats['means']['Recall@50'],100*stats['delta']['MAP@10'],stats['wins'],stats['losses'],
             100*stats['macro'],stats['counts']['gold_added_50'],stats['counts']['gold_lost_50']))
    save(V3/'evaluation'/(run+'_'+split+suffix+'.json'),dict(n=len(rows),name=run,split=split,
         baseline='NoF',rankings=[r['ranking_sha'] for r in rows],cost=info,stages=results,
         seconds=sum(r['seconds'] for r in rows)))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('run')
    p.add_argument('splits',nargs='+',choices=INTERNAL)
    p.add_argument('--abc',nargs='+')
    args=p.parse_args()
    for split in args.splits:
        evaluation(args.run,split,args.abc)
