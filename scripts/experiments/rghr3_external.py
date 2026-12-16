"""Sealed transfer stress test on previously seen LCA and BeetleBox cohorts. No new LLM calls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import time
import numpy as np

from rghr2_data import OUT as V2, EXTERNAL, manifest, ident, generation
from rghr3_data import (ROOT, OUT, tag, read, check, sha, verify, save, checked_rank, store_input)
from rghr3_rank import compute,digest
from rghr3_inventory import HASH
from bug_localization.rghr import Ranking, test_role, unit
from bug_localization.lightweight_hypothesis import definitions
from bug_localization.rghr3_inventory import inventory
from bug_localization.rghr3_calibrate import calibration

LOCK=OUT/'stress_protocol.json'
V2_ID='d448c70f424c43c9518302bc38fa02c4eda04f7f22f4f03b4b1386a680d8c2cc'
VERSION=digest([HASH,sha(Path(__file__))])
ARMS=['B0','P90','NoF','FilterB','FilterBoth','RemoveAll','ClipB','PostClip','UnionFull','UnionClip',
      'UnionPlainClip','CorpusFull','CorpusPlain']
ABC=['B0','NoF','UnionClip','UnionPlainClip','CorpusFull']


def protocol():
    verify()
    check(sha(V2/'protocol.json')==V2_ID,'V2 original protocol')
    earlier=read(V2/'protocol.json')
    for s in EXTERNAL:
        branch=earlier['external'][s]
        path=V2/'manifests'/('lca_body.json' if s=='lca' else 'bb.json')
        check(branch['manifest']==sha(path) and branch['generation']==[sha(generation(s,m)) for m in manifest(s)],
              'Reused cohort changed')
    files=[ROOT/'scripts/experiments'/('rghr3_'+k+'.py') for k in
           ('rank','data','scope','inventory','calibrate','external','external_c','blocks')]
    files+=[ROOT/'src/bug_localization'/('rghr3'+k+'.py') for k in ('','_calibrate','_inventory')]
    files+=[ROOT/'scripts/analysis/rghr3_eval.py',ROOT/'scripts/experiments/rghr2_external_c.py']
    return dict(scope='Post hoc stress test on the two previously seen external cohorts, no selection',
                version=VERSION,reference=sha(OUT/'reference.json'),v2=V2_ID,arms=ARMS,abc=ABC,
                primary='UnionClip versus NoF on AB MAP@10',swe_test=False,
                tests=[['UnionClip','NoF'],['CorpusFull','NoF'],['UnionClip','UnionPlainClip'],['FilterB','NoF']],
                code={p.relative_to(ROOT).as_posix():sha(p) for p in files},
                swe_ab={k:sha(OUT/'evaluation'/('inventory_'+k+'.json')) for k in ('train','validation')})


def prepare(job):
    split,m=job
    root=V2/'external'/ident(split,m)
    info=read(root/'receipt.json')
    check(info['meta']==m and all(sha(root/name)==value for name,value in info['files'].items()),'Corpus changed')
    dest=OUT/'external_inputs'/split/(tag(m)+'.gz')
    if dest.exists():
        check(sha(dest)==dest.with_suffix('.sha256').read_text().strip(),'Input changed')
        x=json.loads(gzip.decompress(dest.read_bytes()))
        check(x['version']==VERSION and x['meta']==m and x['inputs']==sha(root/'receipt.json'),'Stale')
        return x
    base=read(root/'base.json')
    ref=checked_rank(V2/'rankings/trace1'/split/(tag(m)+'.json'))
    check(ref['meta']==base['sample']==m and ref['status']=='ok','Report changed')
    r=Ranking(base)
    a={z['file_path']:z['score'] for z in base['a']}
    graph=json.loads(gzip.decompress((root/'graph.gz').read_bytes()))
    check(all(graph[k]==m[k] for k in ('position','repository','before_fix_sha')),'Graph identity')
    edges=sorted({(r.index[u],r.index[v]) for u,_,v,_,_ in graph['calls']})
    folder=ROOT/'repos'/('lca/lca_py_formatted' if split=='lca' else '')/m['repository']/m['before_fix_sha']
    check(sha(folder/'snapshot.json')==info['snapshot'],'Snapshot changed')
    # All candidate unions below are contained in these two original and two filtered windows.
    prod=[i for i,p in enumerate(r.paths) if not test_role(p)]
    pool=set(prod[:50])|set(sorted(prod,key=lambda i:r.ar[r.paths[i]])[:50])|set(range(min(50,r.n)))
    pool.update(r.index[p] for p in r.a50)
    symbols=[[] for _ in r.paths]
    for i in pool:
        p=r.paths[i]
        src=folder/'source'/p
        check(sha(src)==base['inventory'][p],'Unpaired definitions')
        symbols[i]=sorted(definitions(src.read_bytes().decode('utf-8-sig')))
    with np.load(root/'views.npz',allow_pickle=False) as npz:
        scores=np.full((r.n,5),-np.inf)
        np.maximum.at(scores,npz['index'][:,0],npz['scores'])
    check(np.isfinite(scores).all() and np.max(np.abs(scores[:,0]+1-r.h))<2e-5,'External H drift')
    x=dict(meta=m,version=VERSION,paths=r.paths,edges=edges,body=m['body'],h=r.h.tolist(),
           a=[r.a[p] for p in r.paths],ar=[r.ar[p] for p in r.paths],a_raw=[a[p] for p in r.paths],
           symbols=symbols,inputs=sha(root/'receipt.json'),views={'L':unit(scores[:,3]).tolist()},
           reference={k:ref['methods'][k] for k in ('B0','P90','NoF')})
    store_input(dest,x)
    return x


def apply(job):
    s,m=job
    x=prepare(job)
    def methods(r):
        reduced=[(i,j) for i,j in r.edges if not r.test[i] and not r.test[j]]
        inv,_=inventory(r,dict(a_raw=x['a_raw'],edges=reduced))
        other,traces=calibration(r)
        candidates={**r.exclusion(),**inv,**other}
        check(candidates['RemoveAll']==inv['PostFull'] and candidates['Clip']==inv['PostClip'],'Dependent views')
        return {k:candidates[k] for k in ARMS},traces
    compute(m,'stress',sha(LOCK),methods,root=s,loader=lambda m:x)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['seal','prepare','run'])
    p.add_argument('--sha')
    a=p.parse_args()
    if a.mode=='seal':
        check(LOCK.exists() or not (OUT/'rankings/stress').exists(),'Already compared external rankings')
        save(LOCK,protocol())
        print(sha(LOCK))
    else:
        if a.mode=='run':
            check(sha(LOCK)==a.sha and read(LOCK)==protocol(),'Stress protocol mismatch')
        with ProcessPoolExecutor(6) as pool:
            for s in EXTERNAL:
                start=time.monotonic()
                rows=manifest(s)
                for _ in pool.map(prepare if a.mode=='prepare' else apply,[(s,m) for m in rows]):
                    pass
                print(s,a.mode,len(rows),round(time.monotonic()-start,1),flush=True)
