"""Post-hoc decomposition of depth effects and Joint batch effects on native SWE scores."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from e5_supplement import metrics, read, require, sha
from analyze_e5_views import publish
from score_e5_native import NATIVE, cases, rerank


# Retain every feasible prefix using the Joint logits from each native pass.
PAIRS = [('K10_from20', 'K10'), ('K20', 'K10_from20'),
         ('K10_from50', 'K10'), ('K50', 'K10_from50'),
         ('K20_from50', 'K20'), ('K20_from50', 'K10_from50'), ('K50', 'K20_from50')]


def run(out):
    audit = NATIVE/'analysis/depth/depth-audit.json'
    hashes = read(audit)['cases']
    values = defaultdict(list)
    rows = []
    for row, inp, ref, _, runs, checksum in cases('depth'):
        key = f"{row['position']:04d}.json"
        require(checksum == hashes[key], 'Changed native depth case')
        rows.append(row)
        for n, rec in ((10, ref), (20, runs['K20']), (50, runs['K50'])):
            for k in (10, 20, 50):
                if k > n:
                    continue
                name = f'K{k}' if k == n else f'K{k}_from{n}'
                order = rerank(ref['order'], ref['z'], rec['u'], inp['prior'], k)
                require(set(order[:k]) == set(ref['order'][:k]) and order[k:] == ref['order'][k:]
                        and (k != n or order == rec['ranking']), 'Different prefix rank')
                values[name].append(metrics(row, order))
    require(len(rows) == len(hashes) == 1294, 'Incomplete depth diagnostics')
    flags = [r['status'] == 'failed' for r in rows]
    publish(out, 'depth-fixed', rows, {k: np.array(v) for k, v in values.items()},
            dict.fromkeys(values, flags), PAIRS, dict(depth_audit=sha(audit), post_hoc=True))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error('Specify a new path')
    run(args.output)
