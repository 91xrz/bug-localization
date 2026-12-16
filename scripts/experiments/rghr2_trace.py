"""Generate same-argument witnesses, with explicit constant and report checks."""
import argparse
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import math
from pathlib import Path
import time
import numpy as np
from rghr2_data import (ROOT, OUT, OLD, EXTERNAL, INTERNAL, ident, sha, digest, check, read, save, manifest, generation)
from rghr2_extract import syntax,RECEIPT
from rghr2_rank import inputs
from bug_localization import rghr2_literals as lit
from bug_localization.rghr2_binding import tokens
from bug_localization.rghr_evidence import views

TRACE_ID=digest([sha(Path(__file__)),RECEIPT,sha(Path(lit.__file__))])


def build(split,m):
    start=time.monotonic()
    tag=ident(split,m)
    path=OUT/'traces'/(tag+'.json')
    r,d,checksum=inputs(split,m)
    if path.exists():
        old=read(path)
        check(old['source']==checksum and old['version']==TRACE_ID,'Stale trace')
        return old['counts']
    gen=read(generation(split,m))
    report=tokens(gen['payload']['original_report'])
    query=tokens(gen['hypothesis']['logic'])
    if split in INTERNAL:
        feat=OLD/'features'/f"{m['position']:04d}.npz"
        check(sha(feat)==read(feat.with_suffix('.json'))['npz'],'feature mismatch')
    else:
        feat=OUT/'external'/tag/'views.npz'
        check(sha(feat)==read(feat.parent/'receipt.json')['files']['views.npz'],'feature mismatch')
    with np.load(feat,allow_pickle=False) as z:
        idx=z['index']
        files,cs=views(r.n,idx,z['scores'])
    prefix='lca/lca_py_formatted' if split=='lca' else ''
    folder=ROOT/'repos'/prefix/m['repository']/m['before_fix_sha']
    inv=read(folder/'snapshot.json')
    check(inv['repository']==m['repository'] and inv['commit']==m['before_fix_sha'],'snapshot mismatch')
    @lru_cache(None)
    def fn(j,name):
        p=d['paths'][j]
        return syntax(inv['files'][p],folder/'source'/p)['defs'][name]
    spans=defaultdict(list)
    for p,(j,lo,hi) in enumerate(idx):
        if j<50:spans[j].append((int(lo),int(hi),p))
    @lru_cache(None)
    def at(j,line):
        rows=spans[j]
        match=[k for k,(u,v,x) in enumerate(rows) if u<=line<=v]
        return tuple(max((float(cs[3,rows[(k+s)%len(rows)][2]]) for k in match),default=0.)
                     for s in (0,len(rows)//2))
    n=len(d['paths'])
    strength={key:[0.]*n for key in ('Exact','Relax','Shift','Swap','NoTerms','Exception')}
    winners={key:{} for key in strength}
    samples={}
    counts=Counter()
    for z,a in enumerate(d['rows']):
        i,j=a['i'],a['j']
        if i>=10 or not a['params']:continue
        counts['bound_and_used']+=1
        target=fn(j,a['callee'])
        # Rotating actual expressions changes only explicit identity, never file membership.
        keys=sorted(a['params'])
        swapped={key:a['params'][keys[(k+1)%len(keys)]] for k,key in enumerate(keys)}
        conditions=defaultdict(list)
        events=defaultdict(list)
        for line,params,pred in target['guards']:
            for p in params:
                if p in a['params']:conditions[p].append((line,pred))
        for line,exc,phrase,guards in target['errors']:
            linked={p for _,names,_ in guards for p in names if p in a['params']}
            if not linked:continue
            state=lit.classify(guards,a['params'])
            swapped_state=lit.classify(guards,swapped)
            counts[state]+=1
            if state!=swapped_state:counts['different_after_swap']+=1
            if exc and exc.lower() in report:counts['named_'+state]+=1
            if state not in samples:
                samples[state]=dict(row=z,line=line,exception=exc,guards=guards,linked=sorted(linked),
                                    params=a['params'],caller=d['paths'][i],callee=d['paths'][j],site=a['site'])
            for p in linked:
                for guard,names,pred in guards:
                    if p in names:
                        events[p].append((line,guard,pred,exc,phrase,state,swapped_state))
        for p,(_,actual,_) in a['params'].items():
            used=target['uses'][p]
            if not used:continue
            use_pair=[max(at(j,line)[k] for line in used) for k in (0,1)]
            guard_pair=[max((at(j,line)[k] for line,_ in conditions[p]),default=0.) for k in (0,1)]
            term=tokens(p+' '+actual)
            mixed=tokens(p+' '+swapped[p][1])
            for mode in strength:
                k=int(mode=='Shift')
                active=mixed if mode=='Swap' else term
                match=bool(active & (report|query)) and mode!='NoTerms'
                support=0.
                event=None
                for line,guard,pred,exc,phrase,observed,permuted in events[p]:
                    state=permuted if mode=='Swap' else observed
                    if mode=='Relax':state='unknown'
                    if state=='conflict':continue
                    specific=mode!='NoTerms' and bool((exc and exc.lower() in report) or
                             (tokens(phrase)-tokens(exc)-{'raise','assert','exception'}) & report)
                    fit=1. if state=='consistent' or specific else .5
                    pair=fit*min(at(j,line)[k],at(j,guard)[k])
                    if pair>support:
                        support=pair
                        event=[line,guard,pred,exc,state,specific]
                # Same explicitly bound argument from invocation to use, condition and exception.
                u=min(a['call'][k],use_pair[k])
                b=min(a['call'][k],guard_pair[k])
                e=min(a['call'][k],support)
                value=e if mode=='Exception' else (.5*u+.25*b+.25*e)*(.75+.25*match)
                score=math.sqrt(r.head[i])*value
                if score>strength[mode][j]:
                    strength[mode][j]=float(score)
                    winners[mode][j]=dict(row=z,formal=p,actual=swapped[p][1] if mode=='Swap' else actual,
                      use=max(used,key=lambda line:at(j,line)[k]),event=event,match=match,call=a['site'],
                      guard=max((g for g,_ in conditions[p]),key=lambda line:at(j,line)[k],default=None),
                      u=u,b=b,e=e)
    save(path,dict(source=checksum,version=TRACE_ID,counts=dict(counts),winners=winners,
                   strength=strength,samples=samples,seconds=time.monotonic()-start))
    return dict(counts)

def worker(x):
    return build(*x)

def extract(split,workers=8):
    t=time.monotonic()
    totals,coverage=Counter(),Counter()
    rows=manifest(split)
    with ProcessPoolExecutor(workers) as pool:
        for k,d in enumerate(pool.map(worker,[(split,m) for m in rows]),1):
            totals.update(d)
            coverage.update(key for key,v in d.items() if v)
            if k%100==0:print(split,k,round(time.monotonic()-t,2),flush=True)
    print(split,len(rows),round(time.monotonic()-t,2),dict(totals),dict(coverage),flush=True)
    save(OUT/'trace_coverage'/f'{split}.json',dict(n=len(rows),counts=dict(totals),coverage=dict(coverage),version=TRACE_ID))

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='+',choices=INTERNAL+EXTERNAL)
    opts=parser.parse_args()
    for split in opts.splits:extract(split)
