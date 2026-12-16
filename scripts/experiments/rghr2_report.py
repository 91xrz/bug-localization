"""SWE train/dev only. Hold coarse support fixed and vary the fine correspondence."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
import math
import time

import numpy as np

from rghr2_data import INTERNAL, ROOT, OUT, read, save, check, generation, manifest, sha, ident, digest
from rghr2_extract import syntax
from rghr2_rank import compute
from rghr2_transfer import HASH
from bug_localization import rghr2_report as alg
from bug_localization.rghr2_transfer import combine

VERSION = digest([HASH, sha(Path(alg.__file__)), sha(Path(__file__))])


def one(job):
    split, m = job
    check(split in INTERNAL, 'Training/development only')
    tag = ident(split,m)
    folder = ROOT/'repos'/m['repository']/m['before_fix_sha']
    tf = OUT/'traces'/(tag+'.json')
    upstream = OUT/'rankings/trace1'/(tag+'.json')
    check(sha(upstream) == upstream.with_suffix('.sha256').read_text().strip(), 'Stale reference')
    tr = read(tf)
    check(sha(OUT/'evidence'/(tag+'.json')) == tr['source'], 'Stale evidence')
    source = generation(split,m)
    receipt = digest([VERSION, sha(tf), sha(source)])
    witness = OUT/'report_calls'/(tag+'.json')

    def score(r,d):
        inv = read(folder/'snapshot.json')
        check(inv['commit'] == m['before_fix_sha'] and inv['repository'] == m['repository'], 'Snapshot')

        @lru_cache(None)
        def definition(j, callee):
            path = d['paths'][j]
            return syntax(inv['files'][path], folder/'source'/path)['defs'][callee]

        report = read(source)['payload']['original_report']
        records, n, ambiguous = alg.match(report, d['rows'], definition)
        sig, _ = combine(r, d, tr)
        names = ('B0','P90','Edge','P90_Edge','Trace','P90_Trace','HalfEdge','P90_halfEdge')
        out = {k:sig[k] for k in names}
        h = sig['B0']
        implementation = ~r.tests[:len(h)]
        for mode in ('Relax','Swap','Shift','NoTerms'):
            addon = .125*np.asarray(tr['strength'][mode])
            out['Trace'+mode] = sig['HalfEdge'] + addon
            out['P90_Trace'+mode] = sig['P90_halfEdge'] + addon*implementation
        signals = {k:np.zeros(len(h)) for k in ('Call','Bind','Value','Guard','Both')}
        winners = {key:{} for key in signals}
        counts = Counter(parsed=n, ambiguous=ambiguous, matched=len(records))
        for k, rec in enumerate(records):
            site = d['rows'][rec['row']]
            i, j = site['i'], site['j']
            states = rec['events']
            issue = any(e['issue']=='consistent' for e in states)
            joint = any(e['issue']==e['static']=='consistent' for e in states)
            counts.update('issue_'+e['issue'] for e in states)
            # Use one common score to isolate the effect of each eligibility condition.
            weight = math.sqrt(h[i])*min(site['call'][0], site['target'][0])
            for key,ok in [('Call',True),('Bind',rec['common']),('Value',rec['equal']),
                           ('Guard',issue),('Both',joint)]:
                if ok:
                    counts[key] += 1
                    if weight > signals[key][j]:
                        signals[key][j] = weight
                        winners[key][j] = k
        for key, s in signals.items():
            out['Report'+key] = h+.25*s
            out['P90_Report'+key] = sig['P90'] + .25*s*implementation
        save(witness, dict(receipt=receipt, records=records, counts=dict(counts)))
        return out, winners

    compute(split, m, 'report1', receipt, score)
    item = read(witness)
    check(item['receipt'] == receipt,'Changed report call')
    ref, got = (read(f)['methods'] for f in (upstream, OUT/'rankings/report1'/(tag+'.json')))
    check(all(got[k] == ref[k] for k in (got.keys() & ref.keys())), 'Parent score changed')
    return item['counts']


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=INTERNAL)
    args = p.parse_args()
    rows = manifest(args.split)
    start = time.monotonic()
    counts, coverage = Counter(), Counter()
    with ProcessPoolExecutor(8) as pool:
        for d in pool.map(one, [(args.split,m) for m in rows]):
            counts.update(d)
            coverage.update(k for k,n in d.items() if n)
    summary = dict(n=len(rows), version=VERSION, counts=dict(counts), coverage=dict(coverage))
    save(OUT/'report_coverage'/(args.split+'.json'), summary)
    print(args.split,round(time.monotonic()-start,1),summary)
