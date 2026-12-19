"""Deterministic token-budget microbatches for file-Max training."""

def batches(ids, budget):
    """Length buckets are independent of labels and model outcomes."""
    order = sorted(range(len(ids)), key=lambda i: (len(ids[i]), i))
    group = []
    for i in order:
        if group and max(len(ids[i]), max(len(ids[j]) for j in group)) * (len(group) + 1) > budget:
            yield group
            group = []
        group.append(i)
    if group:
        yield group
