"""Keep the original precision range while refilling B with eligible Q0 files."""
import numpy as np
from .rghr import unit
from .rghr3 import take,support


def reduced(r):
    edges=[(i,j) for i,j in r.edges if not r.test[i] and not r.test[j]]
    weight,caller=support(edges,r.n)
    logic=np.zeros(r.n)
    if len(r.prod):
        logic[r.prod]=unit(r.l[r.prod])
    return weight,logic,caller


def refine(r,signal):
    """Map the old H0 core onto the original [H50,H1] range and assign zero to additions."""
    score=np.zeros(r.n)
    idx=r.head[~r.test[r.head]]
    score[r.head]=unit(r.h[r.head])
    score[idx]+=.25*signal[idx]
    score[r.test]=0.
    if not np.any(score>0) and len(r.eligible):
        score[r.eligible]=unit(r.h[r.eligible])
    return score


def normal(r,raw):
    points=np.zeros(r.n)
    if len(r.eligible):
        points[r.eligible]=unit(raw[r.eligible])
    return points


def precise(r,w,l):
    """When widening the cutoff, keep a fixed half of the old score scale."""
    narrow=refine(r,w*l)
    broad=r.adjust(r.eligible,weight=w,logic=l)
    return normal(r,narrow),normal(r,broad)


def calibration(r):
    out=r.references()
    head=r.eligible
    w,logic,caller=reduced(r)
    core,broad=precise(r,w,logic)
    full,wide=precise(r,r.w,r.l)
    blank=normal(r,refine(r,np.zeros(r.n)))
    arms={'Clip':core,'ClipFullGraph':full,'ClipPlain':blank,'Blend':.5*(core+broad),
          'BlendFullGraph':.5*(full+wide),'Power':broad**2,'PowerPlain':normal(r,r.h)**2,
          'Root':np.sqrt(broad)}
    old=r.exclusion()
    for name in ('RemoveAll','FilterBoth','PlainBoth','OutputUnion'):
        out[name]=old[name]
    for key,x in arms.items():
        out[key]=r.fuse(take(x,head),x,True)
    for name in ('Clip','Blend','Power'):
        x=arms[name]
        out[name+'B']=r.fuse(take(x,head),x)
    # For each of the same 50 non-test documents, change calibration only.
    check=set(out['RemoveAll']['B'])
    if not all(set(out[k]['B'])==check for k in arms):
        raise ValueError('Unmatched B head')
    return out,dict(linked=bool(w[head].any()),n_old=int((~r.test[r.head]).sum()),
        cutoff=int(head[-1])+1 if len(head) else 0,
        gap_old=float(np.ptp(r.h[r.head])),gap_new=float(np.ptp(r.h[head])) if len(head) else 0.)
