"""Isolate post-filtering, A-only spillover, affinity recalibration and scope changes."""
from copy import copy
import numpy as np
from .rghr import unit
from .rghr3 import take, support
from .rghr3_calibrate import refine, normal


def inventory(r,scope):
    out=r.references()
    raw_a=np.asarray(scope['a_raw'])
    prod=r.prod
    if not len(prod):
        raise ValueError('No eligible source for inventory comparison')
    eligible=set(prod.tolist())
    filtered=copy(r)
    filtered.a50=r.a50.intersection(eligible)
    refilled=copy(r)
    a_order=prod[np.argsort(r.ar[prod],kind='stable')[:50]]
    refilled.a50=set(a_order.tolist())
    corpus=copy(refilled)
    corpus.a=np.zeros(r.n)
    corpus.a[a_order]=unit(raw_a[a_order])
    w,_=support(scope['edges'],r.n)
    l=np.zeros(r.n)
    l[prod]=unit(r.l[prod])
    idx=r.eligible
    actual=r.adjust(idx,weight=w,logic=l)
    core=refine(r,w*l)
    pure=refine(r,np.zeros(r.n))
    # No change to original A or the official scorer. These are offline mask counterfactuals.
    for key,values in [('Full',actual),('Clip',core),('Plain',r.h),('PlainClip',pure)]:
        order=take(values,idx)
        for prefix,arm in [('Post',r),('Union',filtered),('Expand',refilled),('Corpus',corpus)]:
            out[prefix+key]=arm.fuse(order,values,True)
    return out,dict(linked=bool(w[idx].any()),eligible_a50=len(filtered.a50),added_a=len(refilled.a50-filtered.a50))
