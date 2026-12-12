"""Frozen-head joint-score targets; labels select pairs but never alter margins."""
from collections import Counter
import hashlib
import itertools
import math


def fused_order(max_order, max_scores, joint_scores, prior):
    head = max_order[:10]
    if len(max_order) != len(set(max_order)) or set(max_scores) != set(max_order) or set(prior) != set(max_order):
        raise ValueError('Invalid frozen Max/prior inventory')
    if set(joint_scores) != set(head):
        raise ValueError('Joint scores must cover exactly the frozen head')
    if not all(math.isfinite(v) for v in [*max_scores.values(), *joint_scores.values(), *prior.values()]):
        raise ValueError('Nonfinite fusion input')
    return sorted(head, key=lambda p: -(.75 * max_scores[p] + .25 * joint_scores[p] + 4 * prior[p])) + max_order[10:]


def teacher_labels(row, scores):
    """The rescue is defined in full-C space, not by the sign of a joint margin."""
    if row['split'] == 'test':
        raise ValueError('Test reports must not receive teacher-derived training labels')
    if row['head'] != row['max_order'][:10]:
        raise ValueError('Frozen head order differs')
    baseline = fused_order(row['max_order'], row['max_scores'], row['baseline_joint_scores'], row['prior'])
    if baseline != row['baseline_final_order']:
        raise ValueError('Baseline full-C order does not reconstruct')
    teacher = fused_order(row['max_order'], row['max_scores'], scores, row['prior'])
    gold = set(row['gold'])
    hard = bool(baseline and baseline[0] not in gold and teacher[0] in gold)
    return {**row, 'teacher_joint_scores': dict(scores), 'teacher_final_order': teacher, 'joint_hard': hard}


def _stable(seed, *parts):
    return hashlib.sha256('|'.join(map(str, (seed, *parts))).encode()).hexdigest()


def joint_pairs(row, count=12, seed=20261204):
    """Equal-weight unique comparisons with signed raw targets and broad coverage."""
    if row['split'] != 'train':
        raise ValueError('Only training reports may receive joint training pairs')
    head = row['head']
    if len(head) != len(set(head)) or head != row['max_order'][:10]:
        raise ValueError('Invalid fixed head')
    if count < 1:
        raise ValueError('Pair budget must be positive')
    target_count = min(count, len(head) * (len(head) - 1) // 2)
    scores = row['teacher_joint_scores']
    if set(scores) != set(head) or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError('Incomplete teacher joint scores')
    if not target_count:
        return []
    expected = teacher_labels(row, scores)
    if expected['joint_hard'] != row['joint_hard'] or expected['teacher_final_order'] != row['teacher_final_order']:
        raise ValueError('Joint rescue labels differ from the frozen full-C definition')
    current = {p: i for i, p in enumerate(row['baseline_final_order'][:10])}
    teacher = {p: i for i, p in enumerate(row['teacher_final_order'][:10])}
    index = {p: i for i, p in enumerate(head)}
    gold = set(row['gold'])
    pairs, used, covered = [], set(), set()

    def add(a, b, kind, ordered=False):
        key = frozenset((a, b))
        if a == b or key in used or len(pairs) >= target_count:
            return False
        if not ordered and index[a] > index[b]:
            a, b = b, a
        pairs.append({'left': a, 'right': b, 'target': scores[a] - scores[b], 'kind': kind})
        used.add(key)
        covered.update((a, b))
        return True

    if row['joint_hard']:
        g, w = row['teacher_final_order'][0], row['baseline_final_order'][0]
        if g not in gold or w in gold:
            raise ValueError('Invalid full-C rescue anchor')
        # This may be negative or zero: z and p contribute to the full-C decision.
        add(g, w, 'joint_rescue', True)
    gold_pairs = [(g, w) for g in head if g in gold for w in head if w not in gold]
    gold_pairs.sort(key=lambda pair: (current[pair[1]], teacher[pair[0]],
                                      _stable(seed, row['id'], 'gold', *pair)))
    gold_budget = min(6, target_count)
    for g, w in gold_pairs:
        if len(pairs) >= gold_budget:
            break
        add(g, w, 'gold_competitor', True)
    universe = list(itertools.combinations(head, 2))
    while len(covered) < len(head) and len(pairs) < target_count:
        candidates = [(a, b) for a, b in universe if frozenset((a, b)) not in used]
        if not candidates:
            break
        a, b = min(candidates, key=lambda pair: (
            -sum(p not in covered for p in pair), sum(min(current[p], teacher[p]) for p in pair),
            _stable(seed, row['id'], 'cover', *pair)))
        add(a, b, 'head_coverage')
    high = sorted(universe, key=lambda pair: (sum(min(current[p], teacher[p]) for p in pair),
                                              _stable(seed, row['id'], 'high', *pair)))
    for a, b in high:
        if len(pairs) >= max(0, target_count - 2):
            break
        add(a, b, 'high_competitor')
    for a, b in sorted(universe, key=lambda pair: _stable(seed, row['id'], 'broad', *pair)):
        if len(pairs) == target_count:
            break
        add(a, b, 'broad_coverage')
    if len(pairs) != target_count:
        raise ValueError('Incomplete joint pair budget')
    return pairs


def describe_rows(rows):
    counts = {'reports': len(rows), 'max_hard': sum(r['max_hard'] for r in rows),
              'upstream_failed': sum(r['status'] != 'ok' for r in rows),
              'pairs': sum(len(r['pairs']) for r in rows)}
    teacher_rows = [r for r in rows if r['joint_hard'] is not None]
    counts['joint_hard'] = sum(r['joint_hard'] for r in teacher_rows) if teacher_rows else None
    counts['hard_cross'] = (dict(sorted(Counter(
        f"max{int(r['max_hard'])}_joint{int(r['joint_hard'])}" for r in teacher_rows).items()))
        if teacher_rows else None)
    counts['pair_kinds'] = dict(sorted(Counter(p['kind'] for r in rows for p in r['pairs']).items()))
    counts['target_signs'] = dict(sorted(Counter(
        'positive' if p['target'] > 0 else 'negative' if p['target'] < 0 else 'zero'
        for r in rows for p in r['pairs']).items()))
    counts['head_fully_covered_reports'] = sum(bool(r['pairs']) and
        {p for pair in r['pairs'] for p in (pair['left'], pair['right'])} == set(r['head']) for r in rows)
    counts['rescue_anchor_signs'] = dict(sorted(Counter(
        'positive' if p['target'] > 0 else 'negative' if p['target'] < 0 else 'zero'
        for r in rows for p in r['pairs'] if p['kind'] == 'joint_rescue').items()))
    return counts
