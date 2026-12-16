"""Counterfactual eligible inventory. Resolve calls again with test paths absent from the snapshot index."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sqlite3
import time
import zlib

from rghr3_data import (OUT, PREP, OLD, INTERNAL, check, read, sha, save, load, verify, tag)
from build_rghr_graph import verified_inputs, VERSION as PARSER
from bug_localization.rghr import test_role
from bug_localization.rghr_graph import resolve_snapshot

VERSION=sha(Path(__file__))


@lru_cache(12)
def connection(repo):
    path=OLD/'graphs'/(repo.replace('/','__')+'-'+PARSER[:12]+'.sqlite3')
    check(path.is_file(),'Missing verified syntax cache')
    return sqlite3.connect(path.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)


@lru_cache(2400)
def syntax(repo,key):
    raw,checksum=connection(repo).execute('select raw, checksum from syntax where sha=?',(key,)).fetchone()
    check(hashlib.sha256(raw).hexdigest()==checksum,'Syntax checksum')
    return json.loads(zlib.decompress(raw))


def build(m):
    p=OUT/'scope'/(tag(m)+'.json')
    if p.exists():
        item=read(p)
        check(item['version']==VERSION and item['meta']==m,'Scope mismatch')
        return item['counts']
    t=time.monotonic()
    x=load(m)
    _,inventory,_=verified_inputs(m)
    ids={f:i for i,f in enumerate(x['paths'])}
    check(ids.keys()=={f['file_path'] for f in inventory}, 'Snapshot inventory mismatch')
    facts={f['file_path']:syntax(m['repository'],f['sha256']) for f in inventory if not test_role(f['file_path'])}
    graph=resolve_snapshot(facts)
    pairs={(ids[u],ids[v]) for u,_,v,_,_ in graph['calls']}
    old={tuple(edge) for edge in x['edges'] if all(x['paths'][i] in facts for i in edge)}
    ref=PREP/(tag(m)+'.json')
    check(sha(ref)==x['inputs']['source'],'A source mismatch')
    a=read(ref)['a']
    ar=[0.]*len(ids)
    for i,file in enumerate(a):
        j=ids[file['file_path']]
        check(i+1==x['ar'][j],'A order')
        ar[j]=file['score']
    stats=dict(new_edges=len(pairs-old),removed_edges=len(old-pairs),reports_changed=int(pairs!=old),
               edges=len(pairs),eligible=len(facts),short=int(len(facts)<50))
    save(p,dict(meta=m,version=VERSION,source=x['inputs']['source'],edges=sorted(pairs),a_raw=ar,
                counts=stats,seconds=time.monotonic()-t))
    return stats


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('splits',nargs='+',choices=INTERNAL)
    args=parser.parse_args()
    selections=verify()
    with ProcessPoolExecutor(10) as pool:
        for s in args.splits:
            t=time.monotonic()
            totals=Counter()
            for k,stat in enumerate(pool.map(build,selections[s],chunksize=6),1):
                totals.update(stat)
                if k%100==0: print(s,k,round(time.monotonic()-t,1),flush=True)
            print(s,'elapsed',round(time.monotonic()-t,1),dict(totals),flush=True)
            save(OUT/'coverage'/(s+'.json'),dict(version=VERSION,n=len(selections[s]),counts=dict(totals)))
