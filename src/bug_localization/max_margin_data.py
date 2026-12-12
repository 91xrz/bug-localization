"""Deterministic report-group splits and raw-margin pairs for Max distillation."""
from collections import Counter, defaultdict
import hashlib
import itertools
import math
import random
import unicodedata


SPLITS = ('train', 'validation', 'test')


def normalized_text(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def text_digest(value):
    value = normalized_text(value)
    return hashlib.sha256(value.encode()).hexdigest() if value else None


def stable_key(seed, *parts):
    return hashlib.sha256('|'.join(map(str, (seed, *parts))).encode()).hexdigest()


def duplicate_groups(rows):
    """Merge identity, body and query equality transitively; ignore empty text."""
    parents = list(range(len(rows)))

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    seen = {}
    for i, row in enumerate(rows):
        keys = [('identity', row['repository'], str(row['issue_id']))]
        keys += [(key, row[key]) for key in ('body_normalized_sha256', 'query_normalized_sha256')
                 if row.get(key)]
        for key in keys:
            if key in seen:
                parents[root(i)] = root(seen[key])
            else:
                seen[key] = i
    result = defaultdict(list)
    for i in range(len(rows)):
        result[root(i)].append(i)
    return sorted(result.values(), key=lambda group: min(rows[i]['position'] for i in group))


def _apportion(total, population, capacity, seed, label):
    if total < 0 or total > sum(capacity.values()):
        raise ValueError('Split quota exceeds eligible population')
    denominator = sum(population.values())
    ideals = {key: total * count / denominator if denominator else 0.
              for key, count in population.items()}
    allocated = {key: min(capacity[key], int(math.floor(ideals[key]))) for key in population}
    while sum(allocated.values()) < total:
        available = [key for key in population if allocated[key] < capacity[key]]
        chosen = min(available, key=lambda key: (-(ideals[key] - allocated[key]),
                                                stable_key(seed, label, key)))
        allocated[chosen] += 1
    return allocated


def stratified_group_split(rows, groups, quotas=None, seed=20261203):
    """Exact hard/ordinary quotas with proportional project strata and whole groups.

    Only duplicate groups require backtracking. Single reports fill the remaining
    integer stratum quotas. A report's force_test flag applies to its whole group.
    """
    quotas = quotas or {'train': {'hard': 100, 'ordinary': 500},
                        'validation': {'hard': 70, 'ordinary': 330}}
    if sorted(i for group in groups for i in group) != list(range(len(rows))):
        raise ValueError('Groups must partition all input reports')
    stratum = lambda i: (rows[i]['repository'], bool(rows[i]['hard']))
    forced = {j for j, group in enumerate(groups) if any(rows[i].get('force_test') for i in group)}
    no_train = {j for j, group in enumerate(groups) if any(rows[i].get('exclude_train') for i in group)}
    eligible = [i for j, group in enumerate(groups) if j not in forced for i in group]
    population = Counter(stratum(i) for i in eligible)
    train_capacity = Counter(stratum(i) for j, group in enumerate(groups)
                             if j not in forced | no_train for i in group)
    targets = {s: {} for s in ('train', 'validation')}
    remaining = dict(population)
    for split in ('train', 'validation'):
        for hard, label in ((True, 'hard'), (False, 'ordinary')):
            counts = {k: v for k, v in population.items() if k[1] == hard}
            cap = {k: min(remaining[k], train_capacity[k]) if split == 'train' else remaining[k]
                   for k in counts}
            allocated = _apportion(quotas[split][label], counts, cap, seed, split + label)
            targets[split].update(allocated)
            for key, value in allocated.items():
                remaining[key] -= value
    singletons = defaultdict(list)
    duplicate = []
    assignment = {j: 'test' for j in forced}
    for j, group in enumerate(groups):
        if j in forced:
            continue
        if len(group) == 1:
            singletons[stratum(group[0])].append(j)
        else:
            duplicate.append(j)
    duplicate.sort(key=lambda j: (-len(groups[j]), stable_key(seed, 'group',
                                                           *[rows[i]['id'] for i in groups[j]])))
    contributions = [Counter(stratum(i) for i in groups[j]) for j in duplicate]
    suffix = [Counter() for _ in range(len(duplicate) + 1)]
    train_suffix = [Counter() for _ in range(len(duplicate) + 1)]
    for k in range(len(duplicate) - 1, -1, -1):
        suffix[k] = suffix[k + 1] + contributions[k]
        train_suffix[k] = train_suffix[k + 1] + (contributions[k] if duplicate[k] not in no_train else Counter())
    used = {s: Counter() for s in ('train', 'validation')}
    failed_states = set()
    ordered_keys = sorted(population)

    def possible(k):
        for key in ordered_keys:
            needs = [targets[s][key] - used[s][key] for s in ('train', 'validation')]
            if min(needs) < 0 or sum(needs) > len(singletons[key]) + suffix[k][key]:
                return False
            if needs[0] > sum(j not in no_train for j in singletons[key]) + train_suffix[k][key]:
                return False
        return True

    def visit(k):
        if not possible(k):
            return False
        if k == len(duplicate):
            return True
        state = (k, tuple(used[s][key] for s in ('train', 'validation') for key in ordered_keys))
        if state in failed_states:
            return False
        j, counts = duplicate[k], contributions[k]
        rng = random.Random(stable_key(seed, 'assignment', *[rows[i]['id'] for i in groups[j]]))
        probabilities = {}
        for split in SPLITS:
            probabilities[split] = sum(count * (targets[split][key] if split != 'test' else
                population[key] - targets['train'][key] - targets['validation'][key]) / population[key]
                for key, count in counts.items()) / len(groups[j])
        preferences = sorted(SPLITS, key=lambda s: -math.log(max(rng.random(), 1e-15)) /
                             max(probabilities[s], 1e-15))
        for split in preferences:
            if split == 'train' and j in no_train:
                continue
            assignment[j] = split
            if split != 'test':
                used[split].update(counts)
            if visit(k + 1):
                return True
            if split != 'test':
                used[split].subtract(counts)
            del assignment[j]
        failed_states.add(state)
        return False

    if not visit(0):
        raise ValueError('Whole duplicate groups cannot satisfy the project strata quotas')
    for key, items in singletons.items():
        items.sort(key=lambda j: stable_key(seed, 'singleton', rows[groups[j][0]]['id']))
        train = targets['train'][key] - used['train'][key]
        validation = targets['validation'][key] - used['validation'][key]
        if train < 0 or validation < 0 or train + validation > len(items):
            raise ValueError('Invalid remaining singleton quota')
        selected_train = set([j for j in items if j not in no_train][:train])
        if len(selected_train) != train:
            raise ValueError('Training exclusion prevents the required quota')
        other = [j for j in items if j not in selected_train]
        selected_validation = set(other[:validation])
        for j in items:
            assignment[j] = ('train' if j in selected_train else
                             'validation' if j in selected_validation else 'test')
    result = {s: [] for s in SPLITS}
    for j, group in enumerate(groups):
        result[assignment[j]].extend(group)
    for split in SPLITS:
        result[split].sort(key=lambda i: rows[i]['position'])
    for split in ('train', 'validation'):
        for hard, label in ((True, 'hard'), (False, 'ordinary')):
            if sum(bool(rows[i]['hard']) == hard for i in result[split]) != quotas[split][label]:
                raise ValueError('Final split quota mismatch')
    return result, {'targets': {split: [{'repository': k[0], 'hard': k[1], 'reports': v}
                                       for k, v in sorted(values.items())]
                               for split, values in targets.items()},
                    'forced_test_groups': sorted(forced),
                    'excluded_train_groups': sorted(no_train),
                    'group_assignment': assignment,
                    'algorithm': 'largest-remainder project/hard quotas; deterministic group backtracking; singleton fill'}


def margin_pairs(row, count=12, seed=20261203):
    """Select distinct unordered pairs, preserving signed raw teacher differences."""
    paths, base, teacher = row['paths'], row['base_order'], row['teacher_order']
    if count < 1 or len(paths) * (len(paths) - 1) // 2 < count:
        raise ValueError('Insufficient distinct file pairs')
    if set(base) != set(paths) or set(teacher) != set(paths) or len(set(paths)) != len(paths):
        raise ValueError('Invalid candidate ranking inventory')
    scores = row['teacher_scores']
    if set(scores) != set(paths) or not all(math.isfinite(x) for x in scores.values()):
        raise ValueError('Incomplete or nonfinite teacher file scores')
    ab_rank, base_rank, teacher_rank = [{p: i for i, p in enumerate(order)} for order in (paths, base, teacher)]
    pairs, seen = [], set()

    def add(left, right, kind, preserve_direction=False):
        key = frozenset((left, right))
        if left == right or key in seen:
            return False
        if not preserve_direction and ab_rank[left] > ab_rank[right]:
            left, right = right, left
        pairs.append({'left': left, 'right': right, 'target': scores[left] - scores[right], 'kind': kind})
        seen.add(key)
        return True

    if row['hard']:
        g, w = teacher[0], base[0]
        if g not in set(row['gold']) or w in set(row['gold']) or scores[g] <= scores[w]:
            raise ValueError('Hard rescue pair must have a strictly positive teacher margin')
        add(g, w, 'hard_rescue', True)
    universe = list(itertools.combinations(paths, 2))
    high = set(base[:6]) | set(teacher[:6])
    high_pairs = [(a, b) for a, b in universe if a in high and b in high]
    high_pairs.sort(key=lambda pair: (
        sum(min(base_rank[p], teacher_rank[p]) for p in pair),
        stable_key(seed, row['id'], 'high', *pair)))
    boundary = []
    for a, b in universe:
        distances = []
        for ranks in (base_rank, teacher_rank):
            if 7 <= ranks[a] <= 11 and 7 <= ranks[b] <= 11 and (ranks[a] < 10) != (ranks[b] < 10):
                distances.append(abs(ranks[a] - 9.5) + abs(ranks[b] - 9.5))
        if distances:
            boundary.append((min(distances), a, b))
    boundary.sort(key=lambda item: (item[0], stable_key(seed, row['id'], 'boundary', *item[1:])))
    coverage = sorted(universe, key=lambda pair: stable_key(seed, row['id'], 'coverage', *pair))
    # At the default budget: hard anchor + 5 competitors, or 6 competitors;
    # four rank8-12 boundary comparisons; two broader comparisons.
    coverage_count = min(2, max(0, count - len(pairs)))
    boundary_count = min(4, max(0, count - len(pairs) - coverage_count))
    high_end = count - coverage_count - boundary_count
    for a, b in high_pairs:
        if len(pairs) >= high_end:
            break
        add(a, b, 'high_competitor')
    boundary_end = min(count - coverage_count, len(pairs) + boundary_count)
    for _, a, b in boundary:
        if len(pairs) >= boundary_end:
            break
        add(a, b, 'top10_boundary')
    for a, b in coverage:
        if len(pairs) == count:
            break
        add(a, b, 'coverage')
    if len(pairs) != count:
        raise ValueError('Could not fill the frozen pair budget')
    return pairs
