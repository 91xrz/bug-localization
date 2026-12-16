"""NoF extension. Hard candidate eligibility and evidence eligibility are independent."""
import math
import numpy as np

from .lightweight_hypothesis import anchors
from .rghr import test_role, unit
from .rghr_evidence import edge_arrays


def support(edges,n):
    src,dst,out,inc=edge_arrays(edges,n)
    best=np.zeros(n)
    source=np.full(n,-1,dtype=int)
    for i,j in zip(src,dst):
        w=1/math.sqrt(1+math.log(out[i])+math.log(inc[j]))
        if w>best[j]:
            best[j]=w
            source[j]=i
    return best,source


def take(values,ids,n=50):
    return ids[np.argsort(-values[ids],kind='stable')[:n]]


class Pool:
    def __init__(self,x):
        self.x=x
        self.paths=x['paths']
        self.n=len(self.paths)
        self.ids=np.arange(self.n)
        self.head=self.ids[:50]
        self.h=np.array(x['h'],dtype=float)
        self.a=np.array(x['a'],dtype=float)
        self.ar=np.array(x['ar'],dtype=int)
        self.a50=set(np.flatnonzero(self.ar<=50).tolist())
        self.test=np.array([test_role(p) for p in self.paths])
        self.prod=self.ids[~self.test]
        self.eligible=self.prod[:50]
        self.l=np.array(x['views']['L'])
        self.edges=[tuple(edge) for edge in x['edges']]
        self.w,self.caller=support(self.edges,self.n)
        self.anchors={}

    def structure(self,pool):
        key=frozenset(pool)
        if key not in self.anchors:
            ids=sorted(pool,key=self.paths.__getitem__)
            sym={self.paths[i]:set(self.x['symbols'][i]) for i in ids}
            values,_=anchors(self.x['body'],sym)
            self.anchors[key]={i:values[self.paths[i]] for i in ids}
        return self.anchors[key]

    def fuse(self,b,raw,remove=False,limit=50,structural_pool=None):
        """Use the unmodified A list, v1 score and tie breaks. Apply an optional exit filter.

        An excluded candidate may still be recalled by A with zero B contribution.
        Ties for files outside the B head follow original Q0 order, excluded paths last.
        """
        paths=self.paths
        pool=self.a50.union(map(int,b))
        e=self.structure(pool if structural_pool is None else structural_pool)
        values=unit(raw[b]) if len(b) else []
        br={int(i):k for k,i in enumerate(b)}
        norm=dict(zip(b,values))
        prior={i:float(.5*self.a[i]+.5*norm.get(i,0.)+.5*e[i]) for i in pool}
        filtered=not self.test[b].any()
        def tie(i):
            return br.get(i,50+i+self.n*int(filtered and self.test[i]))
        order=sorted(pool,key=lambda i:(-prior[i],tie(i),self.ar[i],paths[i]))
        order=[i for i in order if not remove or not self.test[i]][:limit]
        return dict(B=[paths[i] for i in b],AB=[paths[i] for i in order],
                    prior={paths[i]:prior[i] for i in order})

    def adjust(self,idx,coef=.25,role=0.,weight=None,logic=None,bonus=None):
        """Retain Q0 calibration for the requested pool before applying the AB normalization."""
        raw=self.h.copy()
        if not len(idx):
            return raw
        local=self.h[idx]
        h=unit(local)
        x=(self.l if logic is None else logic)[idx]*(self.w if weight is None else weight)[idx]
        value=h*(1-role*self.test[idx])+coef*x*(~self.test[idx])
        if bonus is not None:
            value+=bonus[idx]
        raw[idx]=local.min()+np.ptp(local)*np.maximum(0.,value)
        return raw

    def references(self):
        out={'B0':self.fuse(self.head,self.h)}
        for name,coef in [('P90',0.),('NoF',.25)]:
            raw=self.adjust(self.head,coef,.9)
            out[name]=self.fuse(take(raw,self.head),raw)
        for name,result in out.items():
            expected=self.x['reference'][name]
            if (any(result[k]!=expected[k] for k in ('B','AB')) or
                max((abs(v-expected['prior'][p]) for p,v in result['prior'].items()),default=0)>1e-12):
                raise ValueError(f'{name} replay differs in {self.x["meta"]["position"]}')
            out[name]=expected
        return out

    def exclusion(self):
        out=self.references()
        old=self.adjust(self.head,.25,.9)
        head=take(old,self.head)
        keep=head[~self.test[head]]
        refill=self.eligible
        # Diagnostics without refill. Last output filter leaves original AB priors untouched.
        last=[p for p in out['NoF']['AB'] if not test_role(p)]
        out['OutputOnly']=dict(B=out['NoF']['B'],AB=last,prior={p:out['NoF']['prior'][p] for p in last})
        out['OutputUnion']=self.fuse(head,old,True)
        out['DropB']=self.fuse(keep,old)
        out['DropBoth']=self.fuse(keep,old,True)
        out['TailFill']=self.fuse(take(old,refill),old,True)
        # Equal B membership for all primary comparisons; different order, not different budgets.
        out['PlainB']=self.fuse(refill,self.h)
        out['PlainBoth']=self.fuse(refill,self.h,True)
        raw=self.adjust(refill)
        order=take(raw,refill)
        out['FilterB']=self.fuse(order,raw)
        out['FilterBoth']=self.fuse(order,raw,True)
        # Compare not using any test caller with not using any test file for L normalization either.
        reduced=[(i,j) for i,j in self.edges if not self.test[i] and not self.test[j]]
        w,_=support(reduced,self.n)
        raw=self.adjust(refill,weight=w)
        out['ImplGraph']=self.fuse(take(raw,refill),raw,True)
        logic=np.zeros(self.n)
        if len(self.prod):
            logic[self.prod]=unit(self.l[self.prod])
        raw=self.adjust(refill,weight=w,logic=logic)
        out['RemoveAll']=self.fuse(take(raw,refill),raw,True)
        # Omit tests from the B graph, B calibration and eligible outputs only. A always stays frozen.
        return out
