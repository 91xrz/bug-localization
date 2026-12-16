"""Label-free NoF research reference and the optional implementation-only UnionClip.

Both expect complete pre-fix retrieval rows, file maxima for the independent
logic query, defined symbols and directed cross-file calls. No evaluation
caches, split identifiers or annotations are consulted here.
"""
from collections import Counter
import math

from .lightweight_hypothesis import anchors, normalize
from .rghr import test_role


def _rows(rows):
    order = []
    previous = math.inf
    for rank, row in enumerate(rows, start=1):
        score = row["score"]
        if row["rank"] != rank or not math.isfinite(score) or score > previous:
            raise ValueError("Expected finite scores in retrieval order")
        order.append(row["file_path"])
        previous = score
    if not order or len(set(order)) != len(order):
        raise ValueError("Expected a nonempty ranking of unique files")
    return order


def _scale(scores, paths):
    low = min(scores[p] for p in paths)
    gap = max(scores[p] for p in paths) - low
    return {p: (scores[p] - low) / gap if gap else 0. for p in paths}


def _incoming(calls, ids, allowed):
    pairs = set()
    for src, dst in calls:
        if src not in ids or dst not in ids:
            raise ValueError("Cross-version or missing call endpoint")
        if src != dst and src in allowed and dst in allowed:
            pairs.add((src, dst))
    degree_out = Counter(u for u, _ in pairs)
    degree_in = Counter(v for _, v in pairs)
    best = {}
    for u, v in sorted(pairs, key=lambda pair: ids[pair[0]]):
        value = 1 / math.sqrt(1 + math.log(degree_out[u]) + math.log(degree_in[v]))
        if v not in best or value > best[v][0]:
            best[v] = (value, u)
    return best


def rank_nof(a, b, logic_by_path, calls, report, symbols, *, scope="NoF", explain=False):
    """Return B, AB and AB priors for the frozen NoF reference or UnionClip.

    a and b are descending lists of {file_path, score, rank} with one-based
    ranks over the same file universe. calls contains (caller, callee) paths.
    symbols maps paths to the identifiers used by the original structural
    matcher. Set scope="UnionClip" only if the task excludes test targets.
    """
    if scope not in ("NoF", "UnionClip"):
        raise ValueError("Unsupported NoF scope")
    a_order, b_order = _rows(a), _rows(b)
    ids = {p: i for i, p in enumerate(b_order)}
    if set(a_order) != ids.keys() or set(logic_by_path) != ids.keys():
        raise ValueError("Inconsistent A, B or logic universe")
    if not all(math.isfinite(float(v)) for v in logic_by_path.values()):
        raise ValueError("Non-finite logic score")
    clip = scope == "UnionClip"
    tests = {p for p in b_order if test_role(p)}
    allowed = set(b_order) - tests if clip else set(b_order)
    incoming = _incoming(calls, ids, allowed)
    if not allowed:
        return dict(B=[], AB=[], prior={}, **({"evidence": {}} if explain else {}))

    eligible = [p for p in b_order if p in allowed][:50]
    logic = _scale({p: float(v) for p, v in logic_by_path.items()}, allowed)
    h = normalize(b)
    low, high = b[min(len(b), 50) - 1]["score"], b[0]["score"]
    values, trace = {}, {}
    for path in eligible:
        weight, source = incoming.get(path, (0., None))
        in_head = ids[path] < 50
        bonus = .25 * logic[path] * weight if in_head and path not in tests else 0.
        adjusted = h[path] * (1 - .90 * (path in tests)) + bonus
        values[path] = adjusted if clip else low + (high - low) * adjusted
        if explain:
            trace[path] = dict(q0_rank=ids[path] + 1, test=path in tests, core=in_head,
                               h=h[path], logic=logic[path], caller=source, weight=weight, bonus=bonus)
    fallback = clip and not any(values.values())
    if fallback:
        values = _scale({row["file_path"]: row["score"] for row in b}, eligible)
    b50 = sorted(eligible, key=lambda p: -values[p])
    bn = _scale(values, b50)
    an = normalize(a)
    union = set(a_order[:50]).intersection(allowed).union(b50)
    e, _ = anchors(report, {p: set(symbols[p]) for p in sorted(union)})
    priors = {p: .5 * an[p] + .5 * bn.get(p, 0.) + .5 * e[p] for p in union}
    ar = {p: i for i, p in enumerate(a_order)}
    br = {p: i for i, p in enumerate(b50)}
    order = sorted(union, key=lambda p: (-priors[p], br.get(p, 50 + ids[p]), ar[p], p))[:50]
    result = dict(B=b50, AB=order, prior={p: priors[p] for p in order})
    if explain:
        for p in trace:
            trace[p].update(b_rank=br[p] + 1, b_score=bn[p], fallback=fallback)
        result["evidence"] = trace
    return result
