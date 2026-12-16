"""Controlled restoration of test evidence, preserving the ten-file budget when requested."""
import numpy as np
from .rghr2_rank import methods as first, supports

def band(h,signal,k=10):
    """Stable within-band permutations preserve scores as well as each band's membership."""
    x=h.copy()
    for lo,hi in ((0,k),(k,len(h))):
        order=np.argsort(-signal[lo:hi],kind='stable')
        x[lo+order]=h[lo:hi]
    return x

def rescue(scores,h,t,d):
    """Only retain an existing test score up to that of its supported callee."""
    annotated=scores.copy()
    for a in d['rows']:
        i,j=a['i'],a['j']
        if i>=10 or not t[i] or t[j]:continue
        f=a['flags']
        if f['used'] and (f['arg_report'] or f['exception_exact']):
            annotated[i]=max(annotated[i],min(h[i],np.nextafter(scores[j],0.)))
    return annotated

def methods(r,d):
    scores,winners=first(r,d)
    n=len(d['paths'])
    h,t=r.head[:n],r.tests[:n]
    base=scores['P90']
    sig,_=supports(r,d)
    variants={k:scores[k] for k in ('B0','P90','NoF','P90_Aligned','P90_Shift','Aligned','P90_Edge','Edge')}
    for k in ('NoBranch','NoArgument','NoFview','NoLview','Raise','Guard'):
        variants['P90_'+k]=base+.25*sig[k]*(~t)
    for k in ('P90','P90_Aligned','P90_Shift','Aligned'):
        variants['Band_'+k]=band(h,scores[k])
    variants['Keep']=rescue(scores['P90_Aligned'],h,t,d)
    variants['KeepPath']=rescue(base,h,t,d)
    # Ensure the caller's relevant test is never penalized if the report points directly at it.
    variants['Named']=np.where(t & np.asarray(d['explicit']),h,variants['Keep'])
    variants['NoPathTransfer']=h+.25*(~t)*sig['Aligned']
    # A role-independent upper-level control for the query-independent structural term of v1.
    variants['NoRoleNoF']=h+.25*np.array(d['l'])*np.array(d['weight'])
    return variants,winners
