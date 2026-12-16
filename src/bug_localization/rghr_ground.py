"""Role-aware hypothesis support. The channels below use no fix labels."""
from collections import defaultdict
import math
import random
import numpy as np

from .rghr import rank, unit
from .rghr_knowledge import load_knowledge
from .rghr_evidence import graph_edges, match


def rewire(edges, seed):
    """Directed double-edge swaps keep every node's in/out degree (simple graph)."""
    rng=random.Random(seed)
    pairs=sorted(edges)
    seen=set(pairs)
    for _ in range(5*len(pairs)):
        i,j=rng.randrange(len(pairs)),rng.randrange(len(pairs))
        a,b=pairs[i]
        c,d=pairs[j]
        if a==d or c==b or (a,d) in seen or (c,b) in seen:
            continue
        seen.remove((a,b))
        seen.remove((c,d))
        pairs[i],pairs[j]=(a,d),(c,b)
        seen.update((pairs[i],pairs[j]))
    return seen


def signal(r, edges, f, l, *, roles=False):
    """Reward jointly supported targets near semantically plausible callers."""
    best=np.zeros(r.n)
    witness={}
    for i,j in sorted(edges):
        if i>=10 or j>=50 or (roles and (not r.tests[i] or r.tests[j])):
            continue
        s=min(f[i],l[j])*math.sqrt(r.head[i]*r.head[j])
        if s>best[j]:
            best[j]=s
            witness[j]=i
    return best,witness


def ground(r,g,idx,chunks,files,sem,hypothesis,position,family):
    # One refinement after the monotonic 0/.1/.25/.5 role-only pilot.
    h=r.head
    prior=h*(1-.75*r.tests)
    yield 'P75',r.bounded(prior)
    yield 'P90',r.bounded(h*(1-.90*r.tests))
    k=load_knowledge(position,r.paths)
    for name,view in k.items():
        yield name,r.bounded(h+.25*view.mean(axis=0))
        yield 'P75_'+name,r.bounded(prior+.25*view.mean(axis=0)*(~r.tests))
    f,l=files[2:4]
    calls,imports=graph_edges(r,g)
    # Query-level view consistency describes stability, not factual correctness.
    overlap=len(set(rank(f)[:10]) & set(rank(l)[:10]))/10
    s,witness=signal(r,calls,f,l)
    callee=match(r,g,idx,chunks,files,True)[1]
    boost=prior*s
    yield 'P75_G1',r.bounded(prior+.25*signal(r,calls,r.H,r.H)[0]*prior)
    yield 'P75_sem',r.bounded(prior+.25*prior*sem['B8'])
    yield 'P75_sem_G1',r.bounded(prior+.125*prior*(sem['B8']+signal(r,calls,r.H,r.H)[0]))
    yield 'P75_FL',r.bounded(prior+.25*boost)
    yield 'P75_FN',r.bounded(prior+.25*prior*callee)
    yield 'P75_adaptive',r.bounded(prior+.5*boost*overlap)
    yield 'P75_role_edge',r.bounded(prior+.25*prior*signal(r,calls,f,l,roles=True)[0])
    yield 'P75_import',r.bounded(prior+.25*prior*signal(r,imports,f,l)[0])
    # A file's own role description and the endpoint of an actual call must agree.
    consistency=np.minimum(k['K2'][1],k['K2'][2])
    support=(s+callee)/2 * (.5+.5*consistency)
    for w in (.1,.25,.5):
        yield f'RG@{w}',r.bounded(prior+w*prior*support)
    yield 'RG_no_path',r.bounded(h+.25*h*support)
    yield 'RG_no_F',r.bounded(prior+.25*prior*signal(r,calls,np.ones_like(f),l)[0])
    yield 'RG_no_L',r.bounded(prior+.25*prior*signal(r,calls,f,np.ones_like(l))[0])
    yield 'RG_no_graph',r.bounded(prior+.25*prior*sem['B8']*(.5+.5*consistency))
    yield 'RG_no_K',r.bounded(prior+.125*prior*(s+callee))
    # Direct null contrasts for the file-level P75_FL calculation.
    dirs=[p.rpartition('/')[0] for p in r.paths[:50]]
    same={(i,j) for i,d in enumerate(dirs[:10]) for j,e in enumerate(dirs) if d==e and i!=j}
    rng=random.Random(20261215+position)
    perm=list(range(r.n))
    rng.shuffle(perm)
    for name,relations in [('dir',same),('random',{(perm[i],perm[j]) for i,j in calls}),
                           ('degree',rewire(calls,20261215+position))]:
        yield 'P75_'+name,r.bounded(prior+.25*prior*signal(r,relations,f,l)[0])
    r.traces['hypothesis_support']={'overlap10':overlap,'calls':{
        r.paths[j]:{'caller':r.paths[i],'F':float(f[i]),'L':float(l[j]),'joint':float(s[j]),
                    'definition':float(callee[j]),'knowledge':float(consistency[j]),'gain':float(.25*prior[j]*support[j])}
        for j,i in witness.items()}}
