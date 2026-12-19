"""Separate Max shortlisting from fusion weights, using only the completed K=50 scores."""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from e5_supplement import frozen, read, read_case, metrics, require, sha, sealed
from analyze_e5_views import publish
from score_e5_views import OUT, digest, existing, rerank
from bug_localization.evidence_packets import file_packets

PAIRS = [('E5', 'fixed_z10'), ('E5', 'unit_u10')] + [('K50', n) for n in ('u50', 'fixed_u50', 'unit_u50')]


def gate_rankings(inp, ref, full, u):
    order, z, prior = ref['order'], ref['z'], inp['prior']
    # Keep the K10 and K50 logits separate. Their physical Joint batches may differ.
    # Without a Max pass no Max-derived tie breaker is available. Use AB order.
    return dict(E5=ref['ranking'], K50=full,
                fixed_z10=sorted(order[:10], key=lambda p: -(.75*z[p] + 4*prior[p])) + order[10:],
                unit_u10=sorted(order[:10], key=lambda p: -(ref['u'][p] + 4*prior[p])) + order[10:],
                u50=sorted(inp['paths'], key=lambda p: -u[p]),
                fixed_u50=sorted(inp['paths'], key=lambda p: -(.25*u[p] + 4*prior[p])),
                unit_u50=sorted(inp['paths'], key=lambda p: -(u[p] + 4*prior[p])))


def run(out):
    manifest, rows, summary = frozen('test')
    index = OUT/'analysis/depth/depth-audit.json'
    files = read(index)['cases']
    values = defaultdict(list)
    for row in rows:
        inp, ref = read_case(manifest, summary, row)
        key = f"{row['position']:04d}.json"
        path = OUT/'depth'/key
        require(sha(path) == files[key], 'Unverified depth scores')
        rec = sealed(path)
        require(rec['identity']['input'] == row['input_sha256'], 'Different depth inputs')
        base = existing(inp, ref)['joint']
        added = rec['scores']['joint']
        require(base.keys().isdisjoint(added), 'Repeated Joint packet')
        cache = base | added
        u = {p['file_path']: cache[digest(p['document'])] for p in file_packets(inp['documents'])}
        order, z, prior = ref['order'], ref['z'], inp['prior']
        full = rerank(order, z, u, prior, 50)
        require(len(cache) == len(order) and full == rec['ranks']['C3']['K50']
                and rerank(order, z, u, prior, 10) == ref['ranking'], 'Depth replay differs')
        ranks = gate_rankings(inp, ref, full, u)
        for n, ranking in ranks.items():
            values[n].append(metrics(row, ranking))
    flags = [r['status'] == 'failed' for r in rows]
    publish(out, 'gate', rows, {k: np.asarray(v) for k, v in values.items()}, dict.fromkeys(values, flags),
            PAIRS, dict(depth_audit=sha(index), split=manifest['data/test.json'], frozen=manifest['predictions/test/summary.json']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True, type=Path)
    dest = p.parse_args().output
    if dest.exists():
        p.error('Provide a new directory')
    run(dest)
