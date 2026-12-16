"""Reproducible ranking, separated from metric computation. No SWE test option."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

from rghr3_data import (ROOT, CFG, OUT, INTERNAL, PARSER, check, read, sha, seal, save, tag,
                        verify, checked_rank, load)
from bug_localization import rghr3 as model
from bug_localization.embeddings import digest

VERSION=digest([PARSER,sha(Path(model.__file__)),sha(Path(__file__))])


def compute(m,run,version,algorithm,root='swe',loader=load):
    path=OUT/'rankings'/run/root/(tag(m)+'.json')
    inputs=OUT/('inputs' if root=='swe' else 'external_inputs/'+root)/(tag(m)+'.gz')
    signature=digest([version,sha(inputs),sha(OUT/'reference.json')])
    if path.exists():
        old=checked_rank(path)
        check(old['signature']==signature and old['meta']==m,'Stale result')
        return
    x=loader(m)
    start=time.monotonic()
    r=model.Pool(x)
    methods,explain=algorithm(r)
    for key,item in methods.items():
        check(len(item['B'])==len(set(item['B']))<=50 and
              len(item['AB'])==len(set(item['AB']))<=50 and set(item['prior'])==set(item['AB'])
              and all(0.<=v<=1.5 for v in item['prior'].values()),'Bad budget or prior '+key)
    save(path,dict(signature=signature,meta=m,position=m['position'],status='ok',methods=methods,
                   eligible_count=len(r.prod),witness=explain,seconds=time.monotonic()-start))
    seal(path.with_suffix('.sha256'),(sha(path)+'\n').encode())


def run_one(m):
    compute(m,'exclusion',VERSION,lambda r:(r.exclusion(),{}))


def execute(one,splits):
    selections=verify()
    with ProcessPoolExecutor(10) as pool:
        for s in splits:
            start=time.monotonic()
            list(pool.map(one,selections[s]))
            print(s,len(selections[s]),round(time.monotonic()-start,2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=INTERNAL)
    execute(run_one,p.parse_args().splits)
