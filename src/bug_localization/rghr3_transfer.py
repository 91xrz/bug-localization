"""Can tests still serve as evidence when the task only admits implementation files?"""
from collections import defaultdict
from copy import copy
import math

import numpy as np

from .rghr import unit
from .rghr3 import take
from .rghr3_calibrate import reduced, refine


def mirrored(path, by_stem):
    """Return a unique production path with the same stem and longest matching directory suffix."""
    parts = path.lower().split("/")
    if not parts[-1].endswith(".py"):
        return None
    key = parts[-1][:-3].removeprefix("test_").removesuffix("_test")
    if key in {"", "test", "tests", "__init__", "conftest"}:
        return None
    dirs = [p for p in parts[:-1] if p not in {"test", "tests", "testing"}]
    matches = by_stem.get(key, ())
    best, hit = -1, None
    for candidate in matches:
        common = 0
        for x, y in zip(reversed(dirs), reversed(candidate.lower().split("/")[:-1])):
            if x != y:
                break
            common += 1
        if common > best:
            best, hit = common, candidate
        elif common == best:
            hit = None
    return hit


def evidence(r):
    paths = r.paths
    ids = {p: i for i, p in enumerate(paths)}
    by_stem = defaultdict(list)
    for i in r.prod:
        if paths[i].lower().endswith(".py"):
            by_stem[paths[i].lower().split("/")[-1][:-3]].append(paths[i])
    targets = defaultdict(set)
    for i, j in r.edges:
        if i < 50 and r.test[i] and not r.test[j]:
            targets[i].add(j)
    h = unit(r.h[r.head])
    scores = {key: np.zeros(r.n) for key in ("TestName", "TestCall", "TestPair")}
    traces = []
    for i in r.head[r.test[r.head]]:
        hit = ids.get(mirrored(paths[i], by_stem))
        outgoing = targets[i]
        for j in sorted(outgoing | ({hit} if hit is not None else set())):
            if j >= 50 or not h[i]:
                continue
            if j == hit:
                scores["TestName"][j] = max(scores["TestName"][j], h[i])
            if j in outgoing:
                s = h[i] / math.sqrt(len(outgoing))
                scores["TestCall"][j] = max(scores["TestCall"][j], s)
                if j == hit:
                    scores["TestPair"][j] = max(scores["TestPair"][j], h[i])
            traces.append(dict(test=paths[i], target=paths[j], q0=float(h[i]), degree=len(outgoing),
                               name=j == hit, call=j in outgoing))
    scores["TestEither"] = np.maximum(scores["TestName"], scores["TestCall"])
    return scores, traces


def transfer(r):
    arms = r.references()
    scope = copy(r)
    scope.a50 = {i for i in r.a50 if not r.test[i]}
    w, logic, _ = reduced(r)
    core = r.head[~r.test[r.head]]
    signals, traces = evidence(r)
    signals["UnionClip"] = np.zeros(r.n)
    # Rotations preserve the number and magnitude of raw test evidence values.
    # Apply degree and logic gating after rotation, exactly as for the real pairing.
    for draw in range(5):
        rng = np.random.default_rng(20261216 + 100 * r.x["meta"]["position"] + draw)
        perm = rng.permutation(core)
        shifted = np.zeros(r.n)
        if len(core) > 1:
            shifted[perm] = signals["TestEither"][np.roll(perm, 1)]
        else:
            shifted[perm] = signals["TestEither"][perm]
        signals["TestSwap" + str(draw)] = shifted
    counts = {}
    for name, signal in signals.items():
        bonus = np.maximum(w, signal) * logic
        raw = refine(r, bonus)
        arms[name] = scope.fuse(take(raw, r.eligible), raw, True)
        counts[name] = dict(supported=int((signal[core] > 0).sum()),
                            active=int((bonus[core] > (w * logic)[core]).sum()))
    return arms, dict(counts=counts, linked=bool((w[core] > 0).any()), trace=traces)
