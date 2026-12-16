"""Label-free repository support and fixed-budget B/AB experiments."""
from collections import defaultdict
from functools import lru_cache
import math
import re

import numpy as np

from .lightweight_hypothesis import anchors, normalize

LAMBDAS = (.1, .25, .5)


def test_role(path):
    parts = path.lower().split('/')
    return any(p in {'test','tests','testing'} for p in parts[:-1]) or (
        parts[-1].startswith('test_') or parts[-1].endswith('_test.py'))


def unit(x):
    x = np.asarray(x, dtype=float)
    return (x-x.min())/np.ptp(x) if np.ptp(x)>0 else np.zeros_like(x)


def rank(values):
    """Input indices are aligned to saved H0, which breaks ties here."""
    return np.argsort(-values,kind='stable')


class Ranking:
    def __init__(self, source, body=None, symbols=None):
        a, b = source['a'], source['b']
        self.paths = [r['file_path'] for r in b]
        self.n = len(b)
        self.index = {p:i for i,p in enumerate(self.paths)}
        if (self.index.keys()!={r['file_path'] for r in a} or len(self.index)!=len(a) or len(a)!=len(b)
                or any(r['rank'] != j+1 for rows in (a,b) for j,r in enumerate(rows))):
            raise ValueError('A/B universe or order')
        self.ar = {r['file_path']:r['rank'] for r in a}
        self.a = normalize(a)
        self.a50 = frozenset(r['file_path'] for r in a[:50])
        self.h = np.array([r['score'] for r in b])
        self.head = np.array(list(normalize(b).values()))
        self.H = unit(self.h)
        self.tests = np.array([test_role(p) for p in self.paths])
        self.body, self.symbols = body, symbols
        self.base_union = self.a50.union(self.paths[:50])
        self.anchor = {self.base_union:source['anchor']}
        self.traces = {}

    def result(self, values=None, fixed=False):
        """Cache v1 IDF only for identical candidate unions. Keep full B ranks for ties."""
        if values is None:
            values = self.h
        if values.shape!=(self.n,) or not np.isfinite(values).all():
            raise ValueError('Bad B score')
        order = rank(values)
        if fixed and set(order[:50])!=set(range(min(50,self.n))):
            raise ValueError('Head-only method changed B membership')
        br = np.empty(self.n, dtype=int)
        br[order] = np.arange(self.n)
        b50 = [self.paths[i] for i in order[:50]]
        pool = self.a50.union(b50)
        if pool not in self.anchor:
            if self.symbols is None or self.body is None:
                raise ValueError('Missing features for changed union')
            self.anchor[pool] = anchors(self.body, {p:self.symbols[self.index[p]] for p in sorted(pool)})[0]
        e = self.anchor[pool]
        high, low = float(values[order[0]]), float(values[order[min(49,self.n-1)]])
        def score(p):
            s = float(values[self.index[p]])
            b = max(0.,min(1.,(s-low)/(high-low))) if high>low else 0.
            return .5*self.a[p]+.5*b+.5*e[p]
        prior = {p:score(p) for p in pool}
        result = sorted(pool,key=lambda p:(-prior[p],br[self.index[p]],self.ar[p],p))[:50]
        return {'B':b50,'AB':result,'prior':{p:prior[p] for p in result}}

    def bounded(self, adjusted):
        # Restore exact H0 tail, including ties at the 50th file.
        low = self.h[min(49,self.n-1)]
        out = self.h.copy()
        out[:50] = low + (self.h[0]-low)*np.maximum(0,adjusted[:50])
        return out

    def role_controls(self, graph):
        # Only change existing head weights. No path ever leaves the universe.
        sources = defaultdict(set)
        for src, _, dst, _, _ in graph['calls']:
            a,b = self.index[src],self.index[dst]
            if a<50 and b<50 and self.tests[a] and not self.tests[b]:
                sources[a].add(b)
        gate = np.zeros(self.n)
        transfer = np.zeros(self.n)
        paired = np.zeros(self.n)
        for a, neighbours in sources.items():
            gate[a] = self.head[a]
            for b in sorted(neighbours):
                transfer[b] = max(transfer[b],self.head[a]*self.head[b]/math.sqrt(len(neighbours)))
                paired[b] = max(paired[b],self.head[a]*self.head[b])
        for w in LAMBDAS:
            yield f'R_path@{w}',self.bounded(self.head*(1-w*self.tests))
            yield f'R_gate@{w}',self.bounded(self.head-w*gate)
            yield f'R_transfer@{w}',self.bounded(self.head+w*(transfer-gate))
            yield f'R_path_call@{w}',self.bounded(self.head*(1-w*self.tests)+w*paired)
