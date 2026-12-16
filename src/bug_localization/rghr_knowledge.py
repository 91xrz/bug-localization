"""Lexical hypothesis support against four cumulative pre-fix file descriptions."""
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path
import re

import numpy as np

from .rghr_graph import GRAPH_ROOT, graph_path

CACHE = GRAPH_ROOT.parent / 'knowledge'
KEYS = ('K0', 'K1', 'K2', 'K3')
VIEWS = ('context', 'functionality', 'logic')
VERSION = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
TOKEN = re.compile(r'[A-Z]+(?=[A-Z][a-z]|[^A-Za-z]|$)|[A-Z]?[a-z]+|[0-9]+')
STOP = frozenset(('and are also but can could did does for from has have how into its may might not '
                  'should than that the their then there these this those through under was when where '
                  'which while will with would def class self cls return none true false function functions '
                  'method methods module modules file files code').split())


@lru_cache(maxsize=50000)
def _terms(text):
    return frozenset(t.lower() for t in TOKEN.findall(text)
                     if len(t) >= 3 and not t.isdigit()) - STOP


def _neighbours(calls):
    """At most eight actual callees and eight callers per file by site count."""
    outgoing, incoming = defaultdict(Counter), defaultdict(Counter)
    for a, fn, b, callee, _ in calls:
        outgoing[a][b, callee] += 1
        incoming[b][a, fn] += 1
    fields = defaultdict(set)
    for index in (outgoing, incoming):
        for path, counts in index.items():
            for (other, func), _ in sorted(counts.items(), key=lambda row: (-row[1], row[0]))[:8]:
                fields[path].update(_terms(other), _terms(func))
    return fields


def knowledge(graph, paths, hypothesis):
    """Return K0..K3 with shape [context/functionality/logic, file index].

    Terms are binary within a document. Each query uses its full vocabulary as
    denominator, including words unseen in this snapshot. No labels are inputs.
    """
    if not paths or len(set(paths)) != len(paths) or set(paths) != graph['symbols'].keys():
        raise ValueError('Knowledge requires the exact graph file universe')
    queries = [_terms(hypothesis[v]) for v in VIEWS]
    vocabulary = sorted(set().union(*queries))
    if not vocabulary:
        return {k: np.zeros((3, len(paths)), dtype='<f4') for k in KEYS}
    word_id = {word: i for i, word in enumerate(vocabulary)}
    query = np.asarray([[word in q for word in vocabulary] for q in queries], dtype=float)
    presence = np.zeros((4, len(vocabulary), len(paths)), dtype=bool)
    neighbours = _neighbours(graph['calls'])
    for i, path in enumerate(paths):
        path_tokens = _terms(path)
        signatures, docs = set(), set()
        for qual, _, _, signature, doc in graph['symbols'][path]:
            signatures.update(_terms(qual), _terms(signature))
            docs.update(_terms(doc))
        docs.update(_terms(graph['module_docs'][path]), _terms(graph['comments'][path]))
        for level, terms in enumerate((path_tokens, signatures, docs, neighbours[path])):
            for word in terms.intersection(word_id.keys()):
                presence[level, word_id[word], i] = True
    np.logical_or.accumulate(presence, axis=0, out=presence)
    output = {}
    for level, key in enumerate(KEYS):
        matrix = presence[level]
        # Smoothed Robertson IDF, equivalent to log(1+(N-df+0.5)/(df+0.5)).
        weights = query * np.log((len(paths) + 1.) / (matrix.sum(axis=1) + .5))
        denom = weights.sum(axis=1, keepdims=True)
        weights /= np.where(denom > 0, denom, 1.)
        output[key] = np.clip(np.einsum('ij,jk->ik', weights, matrix), 0., 1.).astype('<f4')
    return output


def path_digest(paths):
    return hashlib.sha256(json.dumps(list(paths), ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def load_knowledge(position, paths):
    """Verify graph identity, path order, algorithm, shape, value range and archive hash."""
    path = CACHE / f'{position:04d}.npz'
    info = json.loads(path.with_suffix('.json').read_bytes())
    data = path.read_bytes()
    if (info['meta']['position'] != position or info['version'] != VERSION
            or info['graph'] != graph_path(position).with_suffix('.sha256').read_text().strip()
            or info['path_digest'] != path_digest(paths) or info['npz'] != hashlib.sha256(data).hexdigest()):
        raise ValueError(f'Knowledge identity mismatch at {position}')
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        if set(archive.files) != set(KEYS):
            raise ValueError('Missing knowledge layer')
        scores = {k: archive[k] for k in KEYS}
    if any(v.shape != (3, len(paths)) or v.dtype != np.float32 or not np.isfinite(v).all()
           or v.min() < 0 or v.max() > 1 for v in scores.values()):
        raise ValueError('Invalid knowledge matrix')
    return scores
