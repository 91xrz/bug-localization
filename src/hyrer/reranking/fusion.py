"""Shared-adapter file scoring. Sampling and ranking are independent of teacher targets."""
from fractions import Fraction
import hashlib
import math


def select_pairs(report_id, max_order, gold, seed=20261203):
    """Freeze up to 12 label pairs without consulting teacher scores, using 1-based Max ranks."""
    if len(set(max_order)) != len(max_order):
        raise ValueError('Duplicate Max files')
    labels = set(gold)
    def key(path):
        return hashlib.sha256(f'{seed}\n{report_id}\n{path}'.encode()).digest()

    positives = sorted(labels.intersection(max_order), key=key)
    negative = [p for p in max_order if p not in labels]
    if not positives or not negative:
        return []
    target = min(12, len(negative) * len(positives))
    rank = {p: i for i, p in enumerate(max_order, 1)}
    high = negative[:6]
    other = negative[6:]
    boundary = sorted(other, key=lambda p: (abs(rank[p] - 10.5), rank[p]))[:4]
    remaining = sorted(set(other) - set(boundary), key=key)
    queue = [(p, 'high') for p in high] + [(p, 'boundary') for p in boundary]
    queue += [(p, 'coverage') for p in remaining[:2]]
    pairs, seen = [], set()
    for i, (neg, kind) in enumerate(queue):
        if len(pairs) == target:
            break
        pos = positives[i % len(positives)]
        pairs.append(dict(left=pos, right=neg, kind=kind))
        seen.add((pos, neg))
    for neg in sorted(negative, key=key):
        if len(pairs) == target:
            break
        offset = len(pairs)
        for j in range(len(positives)):
            pos = positives[(offset + j) % len(positives)]
            if (pos, neg) not in seen:
                pairs.append(dict(left=pos, right=neg, kind='fill'))
                seen.add((pos, neg))
            if len(pairs) == target:
                break
    return pairs


def file_max(paths, documents, scores):
    best = {}
    for doc, score in zip(documents, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError('Nonfinite chunk score')
        path = doc['file_path']
        best[path] = max(score, best.get(path, -math.inf))
    if set(paths) != best.keys() or len(paths) != len(best):
        raise ValueError('Incomplete or duplicate file inventory')
    return sorted(paths, key=lambda p: -best[p]), best


def fuse(order, z, u, prior):
    head = order[:10]
    if (set(head) != u.keys() or set(order) != z.keys() or z.keys() != prior.keys()
            or len(order) != len(z) or not all(math.isfinite(v) for scores in (z, u, prior)
                                               for v in scores.values())):
        raise ValueError('Incorrect Max head, priors or nonfinite scores')
    return sorted(head, key=lambda p: -(.75 * z[p] + .25 * u[p] + 4 * prior[p])) + order[10:]


def exact_ap(order, gold):
    labels = set(gold)
    hits = 0
    result = Fraction()
    for rank, path in enumerate(order[:10], 1):
        if path in labels:
            hits += 1
            result += Fraction(hits, rank)
    return result / max(1, len(labels))


def best_trial(trials):
    """Use exact AP sums, never rounded summaries, for the common development cohort."""
    return max(trials, key=lambda t: (Fraction(t['ap_sum']), t['top1_hits'], -t['epoch'],
                                     -t['learning_rate'], -t['seed']))
