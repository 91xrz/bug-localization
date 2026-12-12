"""Bounded score fusion; separate from the immutable raw-logit experiments."""
import math
import numpy as np

from .coefficient_search import METRICS, _metrics, validate_case
from .lightweight_hypothesis import normalize


def minmax(values):
    values = np.asarray(values, dtype=float)
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("Require nonempty finite scores")
    span = float(np.ptp(values))
    return (values-values.min())/span if span else np.zeros_like(values)


def weights(coefficients):
    alpha, gamma, beta, eta = coefficients
    if not all(math.isfinite(x) for x in coefficients) or not (
        0 <= alpha <= 1 and gamma >= 0 and 0 <= beta <= 1 and 0 <= eta <= 1
    ):
        raise ValueError("Invalid normalized fusion parameters")
    return {"AB": [alpha/(1+gamma), (1-alpha)/(1+gamma), gamma/(1+gamma)],
            "C": [(1-eta)*(1-beta), (1-eta)*beta, eta]}


def rank(case, coefficients):
    weights(coefficients)
    if case['status'] != 'ok':
        return [], []
    validate_case(case)
    alpha, gamma, beta, eta = coefficients
    aa, bb = normalize(case['a']), normalize(case['b'])
    ar = {r['file_path']: r['rank'] for r in case['a']}
    br = {r['file_path']: r['rank'] for r in case['b']}
    paths = sorted(case['anchor'])
    z = dict(zip(paths, minmax([case['max'][p] for p in paths])))
    u = dict(zip(paths, minmax([case['joint'][p] for p in paths])))
    p = {f: alpha*aa[f]+(1-alpha)*bb[f]+gamma*case['anchor'][f] for f in paths}
    # A positive common division does not change AB order; preserve exact old ties.
    ab = sorted(paths, key=lambda f: (-p[f], br[f], ar[f], f))[:50]
    base = sorted(ab, key=lambda f: -case['max'][f])
    final = sorted(base[:10], key=lambda f: -((1-eta)*((1-beta)*z[f]+beta*u[f])+eta*p[f]/(1+gamma)))
    return final+base[10:], ab


def evaluate_grid(case, gold, ab_grid, c_grid):
    if not gold:
        raise ValueError("No labels")
    if case['status'] != 'ok':
        return np.zeros((len(ab_grid)*len(c_grid),len(METRICS))), np.zeros((len(ab_grid),len(METRICS)))
    validate_case(case)
    aa, bb = normalize(case['a']), normalize(case['b'])
    ar={r['file_path']:r['rank'] for r in case['a']};br={r['file_path']:r['rank'] for r in case['b']}
    paths=sorted(case['anchor'],key=lambda p:(br[p],ar[p],p))
    a=np.array([aa[p] for p in paths]);b=np.array([bb[p] for p in paths]);e=np.array([case['anchor'][p] for p in paths])
    raw_z=np.array([case['max'][p] for p in paths]);z=minmax(raw_z);u=minmax([case['joint'][p] for p in paths])
    alpha,gamma=np.asarray(ab_grid).T
    prior=alpha[:,None]*a+(1-alpha[:,None])*b+gamma[:,None]*e
    ab=np.argsort(-prior,axis=1,kind='stable')[:,:50]
    base=np.take_along_axis(ab,np.argsort(-raw_z[ab],axis=1,kind='stable'),axis=1)
    head=base[:,:10]
    ph=np.take_along_axis(prior/(1+gamma[:,None]),head,axis=1)
    beta,eta=np.asarray(c_grid).T
    score=(1-eta[None,:,None])*((1-beta[None,:,None])*z[head][:,None,:]+beta[None,:,None]*u[head][:,None,:])+eta[None,:,None]*ph[:,None,:]
    permutations=np.argsort(-score,axis=2,kind='stable')
    orders=np.take_along_axis(np.broadcast_to(head[:,None,:],permutations.shape),permutations,axis=2)
    relevant=np.array([p in set(gold) for p in paths])
    tail=relevant[base[:,10:]].sum(axis=1)[:,None]
    result=_metrics(relevant[orders],tail,len(set(gold))).reshape(-1,len(METRICS))
    ab_hits=relevant[ab]
    return result,_metrics(ab_hits[:,:10],ab_hits[:,10:].sum(axis=-1),len(set(gold)))
