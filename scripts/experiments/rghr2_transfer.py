"""Apply the fixed extraction and aggregate controls. Externally restricted to sealed comparisons."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time
from rghr2_data import (read, sha, digest, manifest, ident, check, OUT, INTERNAL, EXTERNAL)
from rghr2_rank import compute
from rghr2_trace import TRACE_ID
from rghr2_guard import GUARD
from bug_localization import rghr2_transfer as alg

HASH=digest([GUARD,TRACE_ID,sha(Path(alg.__file__)),sha(Path(__file__))])

def score(job):
    split,m,include=job
    tag=ident(split,m)
    tp=OUT/'traces'/(tag+'.json')
    trace=read(tp)
    check(trace['version']==TRACE_ID and trace['source']==sha(OUT/'evidence'/(tag+'.json')),'Stale trace')
    def combine(r,d):
        return alg.combine(r,d,trace)
    compute(split,m,'trace1',digest([HASH,sha(tp)]),combine,include)

def run(split,include=None):
    check(split in INTERNAL or (split in EXTERNAL and include),'External set needs lock')
    with ProcessPoolExecutor(8) as pool:
        t=time.monotonic()
        rows=manifest(split)
        list(pool.map(score,[(split,m,include) for m in rows]))
        print(split,len(rows),round(time.monotonic()-t,2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=INTERNAL)
    opts=p.parse_args()
    for split in opts.splits:run(split)
