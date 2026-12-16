"""Paired tests, stability and project-held-out simulations for the NoF follow-up."""
import argparse
from collections import Counter
import numpy as np

from rghr3_eval import (CFG, OUT, STATS, data, read, save, check, c_orders, contrast, holm, measures, vector)
from rghr_statistics import inference, METRICS

EXCLUSION=['FilterB','FilterBoth','PlainBoth','RemoveAll']
INVENTORY=['UnionClip','UnionPlainClip','PostClip','UnionFull']
PRIMARY=[tuple(a) for a in CFG['initial_contrasts']]
FOLLOW=[('UnionClip','NoF'),('UnionClip','UnionPlainClip'),('UnionClip','RemoveAll'),
        ('UnionClip','UnionFull'),('UnionClip','PostClip'),('UnionPlainClip','NoF'),
        ('UnionFull','NoF'),('PostClip','NoF'),('RemoveAll','NoF'),('PlainBoth','NoF')]
OTHER=[('CorpusFull','NoF'),('CorpusFull','CorpusPlain'),('UnionClip','NoLogic'),
       ('UnionClip','NoWeight'),('UnionClip','NoEdge'),('UnionClip','FullGraph'),
       ('UnionClip','Small'),('UnionClip','Large'),('ClipB','NoF'),('ImplGraph','NoF'),
       ('RemoveAll','ImplGraph'),('OutputOnly','NoF'),('Power','NoF'),('Blend','NoF')]


def joined(split,abc=False):
    items={}
    for run in ('exclusion','inventory') if abc else ('exclusion','inventory','calibration','support'):
        rows,names=data(run,split)
        if abc:
            c_orders(rows,run,['NoF','B0','P90']+(EXCLUSION if run=='exclusion' else INVENTORY))
        if not items:
            items={r['position']:r for r in rows}
        else:
            for r in rows:
                a=items[r['position']]
                check(a['gold']==r['gold'] and a['repository']==r['repository'],'Unpaired outcomes')
                if r['linked'] is not None:
                    a['linked']=r['linked']
                for key in names:
                    if key in a:
                        check(all(a[key][s]==r[key][s] for s in a[key].keys() & r[key].keys()),'Duplicate score drift')
                        a[key].update(r[key])
                    else:
                        a[key]=r[key]
    result=list(items.values())
    check(len(result)==CFG['splits'][split],split)
    return result


def extra(t):
    vals=list(t['projects'].values())
    t['positive_projects']=sum(p['delta']>1e-12 for p in vals)
    t['negative_projects']=sum(p['delta']< -1e-12 for p in vals)
    n=np.asarray([x['n'] for x in vals])
    values=n*np.asarray([x['delta'] for x in vals])
    draw=np.random.default_rng(CFG['seed']).integers(len(n),size=(CFG['repetitions'],len(n)))
    t['ci95_project_clusters']=np.quantile(values[draw].sum(axis=1)/n[draw].sum(axis=1),[.025,.975]).tolist()
    return t


def compare(rows,stage,pairs):
    return {first+'-'+ref:extra(contrast(rows,ref,first,stage,CFG)) for first,ref in pairs}


def heldout(train,dev,stage):
    # The method shortlist uses no C outcome and is shared with the no-test fixed-budget comparisons.
    pool=['NoF',*EXCLUSION,*INVENTORY]
    projects=sorted({r['repository'] for r in train+dev})
    selections={}
    for repo in projects:
        search=[r for r in train if r['repository']!=repo]
        scores={}
        for name in pool:
            v={k:np.array([measures(r[name][k][0],r['gold']) for r in search]).mean(axis=0) for k in ('B','AB')}
            scores[name]=dict(B=v['B'][0],AB=v['AB'][0],BR=v['B'][-1],ABR=v['AB'][-1])
        ref=scores['NoF']
        valid=[name for name,t in scores.items() if t['B']>=ref['B'] and
               all(t[k]>=ref[k]-CFG['recall_tolerance'] for k in ('BR','ABR'))]
        best=max(valid,key=lambda name:scores[name]['AB'])
        for r in dev:
            if r['repository']==repo:
                r['LOPO']=r[best]
        selections[repo]=dict(selection=best,n_train=len(search),eligible=valid,training_estimates=scores)
    return dict(folds=selections,paired=extra(contrast(dev,'NoF','LOPO',stage,CFG)))


def average_null(rows,stage):
    projects=[r['repository'] for r in rows]
    def ap(name):
        return np.asarray([measures(r[name][stage][0],r['gold'])[0] for r in rows])
    out={}
    for key in ('Rewire','Shuffle','SwapL'):
        matrix=np.asarray([ap(key+str(d)) for d in range(5)])
        avg=matrix.mean(axis=0)
        real=ap('UnionClip')
        test=extra(inference(real-avg,projects,seed=CFG['seed'],repetitions=CFG['repetitions']))
        test.update(mean_real=float(real.mean()),mean_null=float(avg.mean()),replicates=matrix.mean(axis=1).tolist(),
                    paired_ap=[[r['position'],a,b] for r,a,b in zip(rows,avg.tolist(),real.tolist())])
        out['UnionClip-'+key]=test
    return out


def run(abc):
    training=joined('train')
    dev=joined('validation',abc)
    groups={}
    for stage in (['ABC'] if abc else ['B','AB']):
        cases={'validation':dev} if abc else {'train':training,'validation':dev}
        for split,rows in cases.items():
            branch={'primary':compare(rows,stage,PRIMARY),'followup':compare(rows,stage,FOLLOW)}
            if not abc:
                branch.update(exploratory=compare(rows,stage,OTHER),nulls=average_null(rows,stage))
            for family,tests in branch.items():
                holm(list(tests.values()))
                for k,t in tests.items():
                    if k in ('UnionClip-NoF','UnionClip-UnionPlainClip','UnionClip-Rewire','FilterBoth-NoF','RemoveAll-NoF'):
                        print(split,stage,k,'Δ %+.3f pp, p %.5f, Holm %.5f, projects %d/%d'%(
                            100*t['delta'],t['p_two_sided_paired_randomization'],t['p_holm'],
                            t['positive_projects'],t['negative_projects']),flush=True)
            groups[split+'_'+stage]=branch
        hold=heldout(training,dev,stage)
        groups['LOPO_'+stage]=hold
        print('LOPO',stage,Counter(x['selection'] for x in hold['folds'].values()),hold['paired']['delta'],flush=True)
    save(STATS/('paired_abc.json' if abc else 'paired.json'),groups)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--abc',action='store_true')
    run(p.parse_args().abc)
