"""File-level pair sampling and Max aggregation for the single route."""
import hashlib
import math


def select_pairs(report_id, max_order, gold, seed=20261203):
    if len(set(max_order)) != len(max_order):
        raise ValueError('Duplicate Max files')
    labels = set(gold)

    def key(path):
        return hashlib.sha256(f'{seed}\n{report_id}\n{path}'.encode()).digest()

    positives = sorted(labels.intersection(max_order), key=key)
    negatives = [path for path in max_order if path not in labels]
    if not positives or not negatives:
        return []
    target = min(12, len(positives) * len(negatives))
    rank = {path: index for index, path in enumerate(max_order, 1)}
    high = negatives[:6]
    other = negatives[6:]
    boundary = sorted(other, key=lambda path: (abs(rank[path] - 10.5), rank[path]))[:4]
    remaining = sorted(set(other) - set(boundary), key=key)
    queue = [(path, 'high') for path in high]
    queue += [(path, 'boundary') for path in boundary]
    queue += [(path, 'coverage') for path in remaining[:2]]
    pairs, seen = [], set()
    for index, (negative, kind) in enumerate(queue):
        if len(pairs) == target:
            break
        positive = positives[index % len(positives)]
        pairs.append({'left': positive, 'right': negative, 'kind': kind})
        seen.add((positive, negative))
    for negative in sorted(negatives, key=key):
        if len(pairs) == target:
            break
        offset = len(pairs)
        for index in range(len(positives)):
            positive = positives[(offset + index) % len(positives)]
            if (positive, negative) not in seen:
                pairs.append({'left': positive, 'right': negative, 'kind': 'fill'})
                seen.add((positive, negative))
            if len(pairs) == target:
                break
    return pairs


def file_max(paths, documents, scores):
    best = {}
    for document, score in zip(documents, scores, strict=True):
        if not math.isfinite(score):
            raise ValueError('Nonfinite reranker score')
        path = document['file_path']
        best[path] = max(score, best.get(path, -math.inf))
    if set(paths) != best.keys() or len(paths) != len(best):
        raise ValueError('Incomplete file inventory')
    return sorted(paths, key=lambda path: (-best[path], path)), best
