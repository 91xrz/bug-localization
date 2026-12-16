"""Retain a graph fallback, weight supported arguments, protect tests without extra slots."""
import numpy as np
from .rghr2_guard import band
from .rghr2_rank import methods as prior

def combine(r,d,tr):
    signals,witness=prior(r,d)
    base=signals['P90']
    h=signals['B0']
    t=r.tests[:len(h)]
    edge=(signals['Edge']-h)*4.
    x=np.asarray(tr['strength']['Exact'])
    new={k:signals[k] for k in ('B0','P90','NoF','Edge','P90_Edge','P90_Aligned','Aligned')}
    for k,v in tr['strength'].items():
        signal=np.asarray(v)
        new[k]=h+.25*signal
        new['P90_'+k]=base+.25*signal*(~t)
    # Equal contribution of a coarse recall signal and the same-parameter evidence.
    joined=(edge+x)/2.
    new['Trace']=h+.25*joined
    new['P90_Trace']=base+.25*joined*(~t)
    new['P90_halfEdge']=base+.125*edge*(~t)
    new['HalfEdge']=h+.125*edge
    new['HalfPath']=h*(1-.5*t)+.25*joined*(~t)
    new['BandRole']=band(h,base)
    new['BandTrace']=band(h,new['P90_Trace'])
    # A top test retains its original evidence unless an implementation outranks it naturally.
    # Preserve all B0 first-ten members while giving priority to implementation evidence.
    protected=band(h,new['P90_Trace'])
    new['Reserve']=h.copy()
    new['Reserve'][:10]=protected[:10]
    # Outside top ten, avoid exchanging a candidate from a different role on path alone.
    new['Unmasked']=h+.25*joined*(~t)
    return new,witness
