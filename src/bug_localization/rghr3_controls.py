"""Matched support controls for filling B after filtering the evaluation scope."""
from collections import Counter
from copy import copy

import numpy as np

from .rghr import unit
from .rghr3 import support, take
from .rghr3_calibrate import reduced,refine
from .rghr_ground import rewire


def matched(r,seed=20261216,draws=5):
    out=r.references()
    scope=copy(r)
    scope.a50={i for i in r.a50 if not r.test[i]}
    w,l,caller=reduced(r)
    head=r.eligible
    core=r.head[~r.test[r.head]]
    h=np.zeros(r.n)
    h[r.head]=unit(r.h[r.head])
    h[r.test]=0.
    positive=core[w[core]>0]
    def mean(v):
        return float(v[positive].mean()) if len(positive) else 0.
    local=np.zeros(r.n)
    if len(head):
        local[head]=unit(l[head])
    full=w*l
    signals={
        'UnionClip':full,'UnionPlainClip':0.*full,
        'NoLogic':w*mean(l),
        'NoWeight':(w>0)*l*mean(w),
        'NoEdge':l*mean(w),
        'FullGraph':r.w*r.l,
        'LocalLogic':w*local,
        'Consensus':full*h,
        'Small':.4*full,'Large':2.*full,
    }
    actual={(i,j) for i,j in r.edges if not r.test[i] and not r.test[j]}
    original=Counter(a for a,b in actual),Counter(b for a,b in actual)
    overlap=[]
    for d in range(draws):
        s=seed+100*r.x['meta']['position']+d
        random=rewire(actual,s)
        if (Counter(a for a,b in random),Counter(b for a,b in random))!=original or any(a==b for a,b in random):
            raise ValueError('Degree-matched null')
        rng=np.random.default_rng(s)
        perm=np.arange(r.n)
        perm[r.prod]=rng.permutation(r.prod)
        renamed={(int(perm[i]),int(perm[j])) for i,j in actual}
        signals['Rewire'+str(d)]=l*support(random,r.n)[0]
        signals['Shuffle'+str(d)]=l*support(renamed,r.n)[0]
        shuffled=l.copy()
        shuffled[positive]=rng.permutation(l[positive])
        signals['SwapL'+str(d)]=w*shuffled
        overlap.append(len(random&actual)/max(len(actual),1))
    for name,value in signals.items():
        scores=refine(r,value)
        out[name]=scope.fuse(take(scores,head),scores,True)
    trace=[]
    table={p:i for i,p in enumerate(out['UnionClip']['B'],1)}
    for j in head:
        index=int(j)
        source=int(caller[j])
        trace.append(dict(file=r.paths[index],original=index+1,final=table[r.paths[index]],
                         H=float(h[j]),L=float(l[j]),W=float(w[j]),
                         source=None if source<0 else r.paths[source],distance=None if source<0 else 1,
                         core=index<50,bonus=float(.25*full[j]) if index<50 else 0.))
    return out,dict(linked=bool(len(positive)),positive=len(positive),core=len(core),trace=trace,overlap=overlap)
