"""V3 descriptive transfer analysis. All original file labels stay in the MAP denominator."""
import argparse
from collections import Counter

from rghr3_eval import (OUT, STATS, data, read, save, check, sha, tag, rg, SEEDS, checked,
                        detailed, contrast, holm, CFG, test_role)
from rghr3_stats import extra
from rghr2_data import OUT as V2

PROTOCOL='cb099e30deeb8cc5d33ffaf41f423857b4f478f4710ec29b13d0cc789a94af7e'


def attach(rows,split,lock):
    before=V2/'external_c'/split
    folder=OUT/'external_c'/split
    audit=rg.sealed(folder/'audit.json')
    check(audit['n']==len(rows) and audit['lock']==PROTOCOL and audit['methods']==lock['abc'],'C inventory')
    costs={}
    for name in lock['abc']:
        sums=Counter()
        failures=Counter()
        peak=0.
        for idx,r in enumerate(rows):
            file=tag(r)+'.json'
            case=folder/name/file
            check(sha(case)==audit['files'][name][idx],'C hash')
            entry=rg.sealed(case)
            line=entry['lineage']
            check(line['position']==r['position'] and line['lock']==PROTOCOL
                  and line['method']==name and set(entry['seeds'])==set(SEEDS) and line['upstream']==r['ranking_sha'],
                  'ABC input changed')
            peak=max(peak,entry['peak_mib'])
            sums.update(seconds=entry['seconds'])
            r[name]['ABC']=[]
            for seed in SEEDS:
                v=entry['seeds'][seed]
                if v['status']!='ok':
                    failures[v['reason']]+=1
                ranks=checked(v['ABC'],v['status'])
                check(not ranks or set(ranks)==set(r[name]['AB'][0]),'Budget changed')
                if name=='B0':
                    prev=rg.sealed(before/'B0'/file)
                    check(prev['lineage']['input_sha']==line['input_sha'] and
                          prev['seeds'][seed]['ABC']==ranks and prev['seeds'][seed]['Max']==v['Max'],
                          'Previous baseline changed')
                sums.update(v['cost'])
                r[name]['ABC'].append(ranks)
        costs[name]=dict(totals=dict(sums),failed=dict(failures),peak_mib=peak)
    return costs


def breakdown(rows,names,stage):
    audits={}
    for name in names:
        metrics=Counter()
        for r in rows:
            tests={p for p in r['gold'] if test_role(p)}
            others=r['gold']-tests
            for gold,key in ((tests,'test'),(others,'other')):
                metrics[key+'_total']+=len(gold)
                for k in (1,10,50):
                    orders=r[name][stage]
                    for actual,old in zip(orders,r['NoF'][stage],strict=True):
                        a=set(actual[:k])&gold
                        b=set(old[:k])&gold
                        metrics[key+'_hits_'+str(k)]+=len(a)/len(orders)
                        metrics[key+'_lost_'+str(k)]+=len(b-a)/len(orders)
                        metrics[key+'_added_'+str(k)]+=len(a-b)/len(orders)
        audits[name]=dict(metrics)
    return audits


def run(abc=False):
    check(sha(OUT/'stress_protocol.json')==PROTOCOL,'Changed stress lock')
    lock=read(OUT/'stress_protocol.json')
    result={}
    for split in ('lca','bb'):
        rows,methods=data('stress',split,True)
        check(set(methods)==set(lock['arms']),'Missing arms')
        names=lock['abc'] if abc else methods
        costs=attach(rows,split,lock) if abc else {}
        for r in rows:
            r['tests']={p for p in r['gold'] if test_role(p)}
            base=read(V2/'external'/split/tag(r)/'base.json')
            r['eligible']=bool(r['tests']&base['inventory'].keys())
        cohorts={'all':rows,'no_test':[r for r in rows if not r['tests']],
                 'with_test':[r for r in rows if r['tests']],'eligible_test':[r for r in rows if r['eligible']]}
        record=dict(n=len(rows),costs=costs,stages={})
        for stage in (['ABC'] if abc else ['B','AB']):
            tests={first+'-'+ref:extra(contrast(rows,ref,first,stage,CFG))
                   for first,ref in lock['tests'] if first in names and ref in names}
            reports={g:dict(n=len(group),methods=detailed(group,names,stage)) for g,group in cohorts.items()}
            record['stages'][stage]=dict(groups=reports,paired=tests,files=breakdown(rows,names,stage))
            print(split,stage,'UnionClip vs NoF')
            for g,val in reports.items():
                a=val['methods']
                print(g,val['n'],'%.6f %.6f %+.3f pp'%(a['NoF']['means']['MAP@10'],
                    a['UnionClip']['means']['MAP@10'],100*a['UnionClip']['delta']['MAP@10']))
        result[split]=record
    for stage in result['lca']['stages']:
        tests=[t for item in result.values() for t in item['stages'][stage]['paired'].values()]
        holm(tests)
    save(STATS/('stress_c.json' if abc else 'stress.json'),result)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--abc',action='store_true')
    run(p.parse_args().abc)
