"""Trace a v1 cross-file call to an explicit site, parameter uses and guarded exceptions."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

from rghr2_data import (ROOT, OUT, OLD, CFG, INTERNAL, PREP, ident, read, check, sha, seal, save,
                        digest, manifest, generation)
from bug_localization import rghr2_binding as bind
from bug_localization.rghr import Ranking
from bug_localization.rghr_graph import load_graph
from bug_localization.rghr_evidence import views

VERSION = sha(Path(bind.__file__))
RECEIPT = digest([VERSION,sha(Path(__file__))])


def raw_inputs(split,m):
    name=f"{m['position']:04d}"
    here=OUT/'external'/ident(split,m)
    if split in INTERNAL:
        feat=OLD/'features'/(name+'.npz')
        base=PREP/(name+'.json')
        meta=read(feat.with_suffix('.json'))
        check(meta['meta']==m and sha(base)==meta['reference'] and sha(feat)==meta['npz'],'v1 score identity')
        graph=load_graph(m['position'])
        x=read(base)
        check(set(graph['modules'])=={r['file_path'] for r in x['b']},'Graph universe')
        ref=read(OLD/'views'/(name+'.json'))['generation_sha256']
    else:
        receipt=read(here/'receipt.json')
        check(receipt['meta']==m and all(sha(here/k)==v for k,v in receipt['files'].items()),'External integrity')
        base=here/'base.json'
        x=read(base)
        feat=here/'views.npz'
        graph=json.loads(gzip.decompress((here/'graph.gz').read_bytes()))
        ref=receipt['gen']
    gen=generation(split,m)
    check(sha(gen)==ref,'Hypothesis changed')
    hyp=read(gen)
    check(all(graph[k]==m[k] for k in ('repository','before_fix_sha','position'))
          and all(x['sample'][k]==v for k,v in m.items()),'Metadata')
    with np.load(feat,allow_pickle=False) as f:
        idx,scores=f['index'],f['scores']
    return x,graph,idx,scores,hyp,sha(base)


def source(split,m,g):
    prefix='lca/lca_py_formatted' if split=='lca' else ''
    folder=ROOT/'repos'/prefix/m['repository']/m['before_fix_sha']
    sm=read(folder/'snapshot.json')
    check(sm['commit']==m['before_fix_sha'] and sm['repository']==m['repository'],'Snapshot')
    if split in INTERNAL:
        check(digest(sm['files'])==g['source_inventory_sha256'],'Input snapshot changed')
    else:
        receipt=read(OUT/'external'/ident(split,m)/'receipt.json')
        check(sha(folder/'snapshot.json')==receipt['snapshot'],'External snapshot changed')
    return folder/'source',sm['files']


@lru_cache(maxsize=96)
def syntax(code_hash,source_file):
    path=OUT/'syntax'/VERSION[:12]/code_hash[:2]/(code_hash+'.gz')
    if path.exists():
        data=json.loads(gzip.decompress(path.read_bytes()))
        check(data['hash']==code_hash and data['parser']==VERSION,'Syntax provenance')
        return data['ast']
    raw=source_file.read_bytes()
    check(hashlib.sha256(raw).hexdigest()==code_hash,'Source hash mismatch')
    ast=bind.extract(raw)
    data=gzip.compress(json.dumps({'hash':code_hash,'parser':VERSION,'ast':ast},
                      ensure_ascii=False,sort_keys=True,separators=(',',':')).encode(),compresslevel=2,mtime=0)
    try:
        seal(path,data)
    except FileExistsError:
        check(path.read_bytes()==data,'Concurrent parse differs')
    return ast


def documents(split,m):
    tag=ident(split,m)
    start=time.monotonic()
    receipt=OUT/'evidence'/(tag+'.json')
    if receipt.exists():
        d=read(receipt)
        check(d['version']==RECEIPT and d['meta']==m and sha(receipt)==receipt.with_suffix('.sha256').read_text().strip(),
              'Changed evidence')
        return d['counts']
    x,g,idx,scores,gen,src_hash=raw_inputs(split,m)
    r=Ranking(x)
    inv,hashes=source(split,m,g)
    h=gen['hypothesis']
    body=gen['payload']['original_report']
    report=bind.tokens(body)
    logic=bind.tokens(h['logic'])
    question=bind.tokens(h['functionality'])
    fs,cs=views(r.n,idx,scores)
    spans=defaultdict(list)
    for a,(i,lo,hi) in enumerate(idx):
        if i<50:spans[i].append((int(lo),int(hi),a))
    @lru_cache(None)
    def value(i,lo,hi,view):
        samples=spans[i]
        indices=[j for j,(u,v,k) in enumerate(samples) if u<=hi and v>=lo]
        if not indices:return (0.,0.)
        return tuple(float(max(cs[view,samples[(j+shift)%len(samples)][2]] for j in indices))
                     for shift in (0,len(samples)//2))
    def best(i,lines):
        if not lines:return [0.,0.]
        return list(map(max,zip(*(value(i,k,k,3) for k in set(lines)))))
    # Preserve any caller outside B50 for the historical NoF control only.
    pairs={(r.index[a],r.index[b]) for a,_,b,_,_ in g['calls']}
    degrees=Counter(i for i,j in pairs)
    incoming=Counter(j for i,j in pairs)
    head=r.paths[:50]
    tops=set(head)
    calls=[e for e in g['calls'] if e[0] in tops and e[2] in tops]
    bysite=Counter((p,fn,k) for p,fn,q,gn,k in calls)
    filedata={p:syntax(hashes[p],inv/p) for p in sorted({p for p,_,q,_,_ in calls}|{q for p,_,q,_,_ in calls})}
    wt=[0.]*len(head)
    for i,j in pairs:
        if j<len(head):
            wt[j]=max(wt[j],1/math.sqrt(1+math.log(degrees[i])+math.log(incoming[j])))
    rows=[]
    counts=Counter(raw_calls=len(calls),candidate_files=len(head),parse_error_files=len(g['parse_errors']))
    for p,fn,q,gn,k in calls:
        i,j=r.index[p],r.index[q]
        linked,status=bind.resolve_edge(filedata[p],filedata[q],fn,gn,k,bysite[p,fn,k]==1)
        counts[status]+=1
        if linked is None:continue
        call,sym,defn,bound=linked
        u,c,e,z=bind.align(defn,bound,report,logic)
        use_lines=[line for ls in u.values() for line in ls]
        guard_lines=[a for a,_,_ in c]
        exc_lines=[n for ev in e for n in (ev[0],ev[3])]
        hit=[ev for ev in e if ev[1] and ev[1].lower() in report]
        mentioned={p for p,(hard,soft) in z.items() if hard}
        hits=[line for v in mentioned for line in u[v]]
        flags={'located':True,'used':bool(u),'condition':bool(c),'raise':bool(e),
               'exception_exact':bool(hit),'arg_report':bool(mentioned),'arg_logic':any(v for _,v in z.values()),
               'relevant_guard':any(mentioned.intersection(terms) for _,terms,_ in c)}
        counts.update(key for key,on in flags.items() if on)
        row=dict(i=i,j=j,caller=fn,callee=sym,site=k,col=call['col'],chain=call['chain'],
                 definition=defn['start'],status=status,call=value(i,k,k,2),
                 target=value(j,defn['start'],defn['end'],3),use=best(j,use_lines),guard=best(j,guard_lines),
                 error=best(j,exc_lines),named_use=best(j,hits),flags=flags,
                 mentions=[p for p in sorted(mentioned)],params={p:[*bound[p],lines[:3]] for p,lines in u.items()},
                 conditions=c[:2],events=(hit or e)[:2])
        rows.append(row)
    # This file contains no labels, no patches, and no information from other versions.
    stats=dict(meta=m,version=RECEIPT,base_sha=src_hash,paths=head,counts=dict(counts),f=fs[2,:50].tolist(),
               l=fs[3,:50].tolist(),weight=wt,top_edges=sorted([i,j] for i,j in pairs if i<50 and j<50),
               rows=rows,explicit=[p in body or (p.rsplit('/',1)[-1] in body and len(p.rsplit('/',1)[-1])>8)
                                   for p in head],seconds=time.monotonic()-start)
    save(receipt,stats)
    seal(receipt.with_suffix('.sha256'),(sha(receipt)+'\n').encode())
    return dict(counts)


def work(args):
    return documents(*args)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('splits',nargs='+',choices=tuple(CFG['reports']))
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.splits:
            start=time.monotonic()
            rows=manifest(split)[:args.limit]
            counts,coverage=Counter(),Counter()
            for i,d in enumerate(pool.map(work,[(split,m) for m in rows]),1):
                counts.update(d)
                coverage.update(k for k,n in d.items() if n)
                if i%40==0: print(split,i,len(rows),round(time.monotonic()-start,1),flush=True)
            print(split,'seconds',round(time.monotonic()-start,2),'counts',dict(counts),'coverage',dict(coverage),flush=True)
            if args.limit is None:
                save(OUT/'coverage'/f'{split}.json',dict(n=len(rows),counts=dict(counts),coverage=dict(coverage),version=RECEIPT))
