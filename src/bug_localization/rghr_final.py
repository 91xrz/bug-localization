"""Matched endpoint ablations. Role correction never removes candidate paths."""
from collections import defaultdict
import math
import numpy as np
from .rghr_evidence import graph_edges, match, edge_arrays
from .rghr_ground import rewire


def compare(r,g,idx,chunks,files,position):
    h=r.head
    base=h*(1-.90*r.tests)
    yield 'P90',r.bounded(base)
    # Strength is tied to the original 1..50 range rather than the min of the corpus.
    pairs,_=graph_edges(r,g)
    _,_,out,inc=edge_arrays(pairs,r.n)
    f,l=files[2:4]
    def paired(edges,F,L):
        v=np.zeros(r.n)
        for i,j in sorted(edges):
            if j<50:
                weight=1/math.sqrt(1+math.log(max(1,out[i]))+math.log(max(1,inc[j])))
                v[j]=max(v[j],min(F[i],L[j])*weight)
        return v
    field=paired(pairs,f,l)
    endpoint=match(r,g,idx,chunks,files,True)[1]
    # The same file-level methodology also applies without the role channel.
    yield 'Target_only',r.bounded(h+.25*endpoint)
    for w in (.1,.25,.5):
        yield f'Target@{w}',r.bounded(base+w*endpoint*(~r.tests))
        yield f'File@{w}',r.bounded(base+w*field*(~r.tests))
    seed=20261215+position
    rng=np.random.default_rng(seed)
    perm=rng.permutation(r.n)
    shuffled={(int(perm[i]),int(perm[j])) for i,j in pairs}
    same={(i,j) for i,p in enumerate(r.paths[:50]) for j,q in enumerate(r.paths[:50])
          if i!=j and p.rpartition('/')[0]==q.rpartition('/')[0]}
    for k,signal in [('NoF',paired(pairs,np.ones_like(f),l)),('NoL',paired(pairs,f,np.ones_like(l))),
                     ('Q0',paired(pairs,r.H,r.H)),('NoEdge',np.minimum(f,l)),
                     ('Directory',paired(same,f,l)),('Degree',paired(rewire(pairs,seed),f,l)),
                     ('Shuffle',paired(shuffled,f,l))]:
        yield k,r.bounded(base+.25*signal*(~r.tests))
    # Head confidence = both query views support an observed relationship, and
    # the file is also locally plausible. Keep the original head membership fixed.
    agreement=np.minimum(f,l)
    yield 'LocalLink',r.bounded(base+.25*endpoint*agreement*(~r.tests))
    yield 'NoDirection',r.bounded(base+.25*paired(pairs|{(v,u) for u,v in pairs},f,l)*(~r.tests))
