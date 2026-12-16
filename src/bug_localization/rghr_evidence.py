"""Independent views, typed dependency evidence and negative controls for RGHR."""
from collections import defaultdict
from functools import lru_cache
import math
import numpy as np
from .rghr import LAMBDAS, unit, rank


def views(n, idx, scores):
    """Use the same file-max affine map for all chunks of a given view."""
    files = np.full((n,5),-np.inf)
    np.maximum.at(files,idx[:,0],scores)
    if not np.isfinite(files).all():
        raise ValueError('Incomplete view scores')
    chunks = np.clip((scores-files.min(0))/np.where(np.ptp(files,axis=0)>0,np.ptp(files,axis=0),1),0,1)
    return np.stack([unit(x) for x in files.T]),chunks.T


def semantic(files, chunks, idx):
    h,c,f,l,fl = files
    same = np.zeros_like(f)
    np.maximum.at(same,idx[:,0],np.minimum(chunks[2],chunks[3]))
    rrf = sum(1./(61+np.argsort(rank(x))) for x in (c,f,l))
    return {'B1':c,'B2':f,'B3':l,'B4':fl,'B5':(c+f+l)/3,'B6':unit(rrf),
            'B7':same,'B8':np.minimum(f,l),'B9g':np.sqrt(f*l),
            'B9h':np.divide(2*f*l,f+l,out=np.zeros_like(l),where=f+l>0)}


def graph_edges(r,g):
    return ({(r.index[u],r.index[v]) for u,_,v,_,_ in g['calls']},
            {(r.index[u],r.index[v]) for u,v in g['imports']})


def edge_arrays(edges,n):
    u,v=np.array(sorted(edges),dtype=int).reshape(-1,2).T
    return u,v,np.bincount(u,minlength=n),np.bincount(v,minlength=n)


def propagate(h, edges, k=5):
    n=len(h)
    u,v,out,inc=edge_arrays(edges,n)
    seed=h.copy()
    seed[k:]=0
    if seed.sum()==0 or not len(u):
        return [np.zeros(n) for _ in range(3)]
    vote = np.zeros(n)
    np.maximum.at(vote,v,seed[u])
    flow = np.bincount(v,weights=seed[u]/np.sqrt(out[u]*inc[v]),minlength=n)
    seed/=seed.sum()
    p=seed.copy()
    for _ in range(30):
        q=.15*seed+.85*(np.bincount(v,weights=p[u]/out[u],minlength=n)+p[out==0].sum()*seed)
        if np.abs(q-p).sum()<1e-8:
            p=q
            break
        p=q
    return vote,unit(flow),unit(p)


def match(r, g, idx, chunks, files, function=False):
    """Bind endpoints before aggregating to files. Preserve the winning witness."""
    f,l = files[2:4]
    caller,callee = np.zeros_like(f),np.zeros_like(l)
    spans=defaultdict(list)
    if function:
        for j,(i,start,end) in enumerate(idx):
            spans[i].append((start,end,j))
    @lru_cache(None)
    def dest(i,name):
        defs=[s for s in g['symbols'][r.paths[i]] if s[0]==name]
        if len(defs)!=1:
            return 0.
        _,a,b,*_ = defs[0]
        return max((chunks[3,j] for x,y,j in spans[i] if a<=y and b>=x),default=0.)
    @lru_cache(None)
    def source(i,line):
        return max((chunks[2,j] for x,y,j in spans[i] if x<=line<=y),default=0.)
    pairs,_=graph_edges(r,g)
    _,_,out,inc=edge_arrays(pairs,r.n)
    records={}
    for p,fn,q,gn,line in g['calls']:
        i,j=r.index[p],r.index[q]
        a,b = (source(i,line),dest(j,gn)) if function else (f[i],l[j])
        weight=1/math.sqrt(1+math.log(out[i])+math.log(inc[j]))
        support=min(a,b)*weight
        if support>caller[i]:
            caller[i]=support
        if support>callee[j]:
            callee[j]=support
            records[j]=[p,fn,q,gn,int(line),float(a),float(b),float(weight),float(support)]
    if function:
        r.traces['function_edges']={str(j):v for j,v in records.items() if j<50}
    return caller,callee,records


def graph_methods(r,g,idx,chunks,files,sem):
    calls,imports=graph_edges(r,g)
    incoming={(j,i) for i,j in calls}
    for direction,edges in [('out',calls),('in',incoming),('both',calls|incoming),
                            ('import',imports),('combined',calls|imports)]:
        vote,flow,ppr=propagate(r.head,edges)
        yield 'G1_'+direction, vote
        if direction in ('out','both'):
            yield 'G2_'+direction, flow
            yield 'G3_'+direction, ppr
            if direction=='out':
                for k in [3,10]:
                    yield f'G1_out{k}',propagate(r.head,edges,k)[0]
                yield 'G2_views',(flow+sem['B5'])/2
    local=sem['B8']
    yield 'G4.1',local
    for function in [False,True]:
        a,b,records=match(r,g,idx,chunks,files,function)
        prefix='G4f' if function else 'G4'
        for i,v in enumerate([a,b,(local+a)/2,(local+b)/2,(local+a+b)/3],2):
            yield f'{prefix}.{i}',v
        if function:
            supported=np.zeros(r.n)
            for j,v in records.items():
                if r.index[v[0]]<5:
                    supported[j]=v[-1]*r.H[j]
            yield 'G5',supported
            r.traces['G5']={str(j):records[j] for j in records if supported[j]>0}


def experiments(r,g,idx,scores,hypothesis,family,position):
    files,chunks=views(r.n,idx,scores)
    sem=semantic(files,chunks,idx)
    if family=='semantic':
        for name,v in sem.items():
            yield name,v
            if name in ('B5','B6','B7','B8','B9g','B9h'):
                for w in LAMBDAS:
                    yield f'{name}@{w}',(1-w)*r.H+w*v
    elif family=='graph':
        for name,v in graph_methods(r,g,idx,chunks,files,sem):
            for w in LAMBDAS:
                # A constant positive scale has no effect on the downstream N.
                # When all graph evidence is absent, this recovers H.
                value=(1-w)*r.H+w*v if np.any(v) else r.h
                yield f'{name}@{w}',value
    else:
        from .rghr_ground import ground
        yield from ground(r,g,idx,chunks,files,sem,hypothesis,position,family)
