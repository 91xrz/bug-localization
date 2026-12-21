"""UnionPlainClip: original A scale, test-path filtering and B-only refill."""
import math



def test_role(path):
    parts = path.replace('\\', '/').lower().split('/')
    return any(p in {'test', 'tests', 'testing'} for p in parts[:-1]) or (
        parts[-1].startswith('test_') or parts[-1].endswith('_test.py'))


def _paths(rows):
    previous = math.inf
    paths = []
    for rank, row in enumerate(rows, 1):
        score = row['score']
        if row['rank'] != rank or not math.isfinite(score) or score > previous:
            raise ValueError('Expected finite scores in descending retrieval order')
        paths.append(row['file_path'])
        previous = score
    if not paths or len(paths) != len(set(paths)):
        raise ValueError('Expected a nonempty ranking of unique files')
    return paths


def _scale(scores, paths):
    low = min(scores[p] for p in paths)
    gap = max(scores[p] for p in paths) - low
    return {p: (scores[p] - low) / gap if gap else 0. for p in paths}


def rank_plain_clip(a, b, report, symbols, *, alpha=.5, gamma=.5):
    """Use complete A/Q0 rankings and pre-fix symbols; never labels or a graph."""
    from .structure import anchors, normalize
    if not 0 <= alpha <= 1 or not 0 <= gamma <= .5:
        raise ValueError('Invalid fusion weights')
    a_order, b_order = _paths(a), _paths(b)
    if set(a_order) != set(b_order):
        raise ValueError('Inconsistent A and B file universe')
    eligible = [p for p in b_order if not test_role(p)][:50]
    if not eligible:
        return dict(B=[], AB=[], prior={})
    h = normalize(b)
    values = {p: h[p] for p in eligible}
    if not any(values.values()):
        values = _scale({r['file_path']: r['score'] for r in b}, eligible)
    b50 = sorted(eligible, key=lambda p: -values[p])
    bn, an = _scale(values, b50), normalize(a)
    union = {p for p in a_order[:50] if not test_role(p)}.union(b50)
    e, _ = anchors(report, {p: set(symbols[p]) for p in sorted(union)})
    prior = {p: alpha * an[p] + (1-alpha) * bn.get(p, 0.) + gamma * e[p] for p in union}
    ar = {p: i for i, p in enumerate(a_order)}
    br = {p: i for i, p in enumerate(b50)}
    ids = {p: i for i, p in enumerate(b_order)}
    order = sorted(union, key=lambda p: (-prior[p], br.get(p, 50+ids[p]), ar[p], p))[:50]
    return dict(B=b50, AB=order, prior={p: prior[p] for p in order})


rank_current_b = rank_plain_clip
