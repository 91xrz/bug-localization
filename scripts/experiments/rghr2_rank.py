"""Explicit scoring/evaluation separation. Baseline and v1 methods must replay exactly."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import time
from pathlib import Path
from rghr2_data import (CFG, OUT, PREP, OLD, EXTERNAL, check, sha, read, manifest,
                        seal, save, ident, digest)
from rghr2_extract import RECEIPT
from bug_localization.rghr import Ranking
from bug_localization import rghr2_rank as alg

SIGN=digest([sha(Path(alg.__file__)),RECEIPT,sha(Path(__file__))])

def inputs(split,m):
    tag=ident(split,m)
    f=OUT/'evidence'/(tag+'.json')
    check(sha(f)==f.with_suffix('.sha256').read_text().strip(),'Edge checksum')
    d=read(f)
    path=OUT/'external'/tag/'base.json' if split in EXTERNAL else PREP/f"{m['position']:04d}.json"
    check(d['meta']==m and d['version']==RECEIPT and d['base_sha']==sha(path),'Metadata drift')
    r=Ranking(read(path))
    check(r.paths[:50]==d['paths'],'B pool drift')
    return r,d,sha(f)

def compute(split,m,run,sign,method_fn,include=None):
    tag=ident(split,m)
    output=OUT/'rankings'/run/(tag+'.json')
    r,d,h=inputs(split,m)
    if output.exists():
        check(sha(output)==output.with_suffix('.sha256').read_text().strip(),'Stale ranking checksum')
        old=read(output)
        check(old['signature']==sign and old['evidence']==h and old['meta']==m,'Stale ranking')
        if include:check(set(old['methods'])==set(include),'Stale arms')
        return
    start=time.monotonic()
    signals,winners=method_fn(r,d)
    methods={}
    for k in include or list(signals):
        result=r.result(None if k=='B0' else r.bounded(signals[k]),True)
        methods[k]=result
    if split not in EXTERNAL:
        prev=OLD/'rankings/controlled1'/f"{m['position']:04d}.json"
        check(sha(prev)==prev.with_suffix('.sha256').read_text().strip(),'v1 ranking checksum')
        past=read(prev)['methods']
        for k in ('B0','P90','NoF'):
            if k not in methods:continue
            for stage in ('B','AB'):
                check(methods[k][stage]==past[k][stage],f'{k} {stage} replay')
            check(max(abs(v-past[k]['prior'][p]) for p,v in methods[k]['prior'].items())<1e-12,'AB prior drift')
    row=dict(signature=sign,evidence=h,position=m['position'],status='ok',meta=m,methods=methods,
             witnesses=winners,seconds=time.monotonic()-start)
    seal(output,json.dumps(row,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode())
    seal(output.with_suffix('.sha256'),(sha(output)+'\n').encode())

def run_one(args):
    split,m=args
    compute(split,m,'line1',SIGN,alg.methods)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=('pilot','train','validation'))
    args=p.parse_args()
    with ProcessPoolExecutor(8) as pool:
        for split in args.splits:
            t=time.monotonic()
            rows=manifest(split)
            list(pool.map(run_one,[(split,m) for m in rows]))
            print(split,len(rows),round(time.monotonic()-t,2),flush=True)
