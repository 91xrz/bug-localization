"""Formal score-normalization and Max-gate controls, without parameter search."""
from fractions import Fraction


def normalized_ranking(inp, rec, method):
    import numpy as np
    from hyrer.reranking.inference import replay
    replay(inp,rec)
    order=rec['order']
    head=order[:10]
    if not head:
        return []
    signals=[[rec['z'][p] for p in head],[rec['u'][p] for p in head],[inp['prior'][p] for p in head]]
    if method=='clip12':
        z,u,p=[np.asarray(s,dtype=np.longdouble) for s in signals]
        scores=.75*np.clip(z-np.median(z),-12,12)+.25*np.clip(u-np.median(u),-12,12)+4*p
    elif method=='minmax':
        z,u,p=[[Fraction(float(v)) for v in s] for s in signals]
        spans=[max(s)-min(s) for s in (z,u)]
        weights=[Fraction(3,8)/spans[0] if spans[0] else Fraction(0),
                 Fraction(1,8)/spans[1] if spans[1] else Fraction(0),Fraction(1,3)]
        scores=[sum(w*v for w,v in zip(weights,s)) for s in zip(z,u,p)]
    else:
        raise ValueError('Expected clip12 or minmax')
    indices=sorted(range(len(head)),key=lambda i:-scores[i])
    return [head[i] for i in indices]+order[10:]


def gate_rankings(inp, reference, full):
    from hyrer.reranking.inference import replay
    replay(inp,reference)
    replay(inp,full)
    if full.get('fusion',{}).get('head')!=50:
        raise ValueError('Gate controls require an independent K50 inference record')
    order,z,prior=reference['order'],reference['z'],inp['prior']
    u=full['u']
    if set(u)!=set(inp['paths']):
        raise ValueError('Missing full-file Joint scores')
    return dict(E5=reference['ranking'],K50=full['ranking'],
                fixed_z10=sorted(order[:10],key=lambda p:-(.75*z[p]+4*prior[p]))+order[10:],
                unit_u10=sorted(order[:10],key=lambda p:-(reference['u'][p]+4*prior[p]))+order[10:],
                u50=sorted(inp['paths'],key=lambda p:-u[p]),
                fixed_u50=sorted(inp['paths'],key=lambda p:-(.25*u[p]+4*prior[p])),
                unit_u50=sorted(inp['paths'],key=lambda p:-(u[p]+4*prior[p])))
