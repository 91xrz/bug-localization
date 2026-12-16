"""One locked B comparison. All decisions are made before opening confirmation predictions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time
import numpy as np

from rghr_prepare import OUT, ROOT, REF, BUNDLE, CFG, read, sha, save
from build_rghr_graph import frozen_test
from rghr_features import array, lookup, PROTOCOL
from bug_localization.rghr import Ranking, unit
from bug_localization.rghr_graph import load_graph, graph_path
from bug_localization.rghr_evidence import graph_edges, edge_arrays
from bug_localization.embeddings import LocalEmbedder,digest
from bug_localization.report_hypothesis import parse_hypothesis

RUN='confirm1'
LOCK=OUT/'freeze.json'
METHOD='NoF'
RESULT=OUT/'rankings'/RUN


def code():
    paths=[ROOT/'scripts/experiments'/f for f in ('run_rghr.py','build_rghr_graph.py','rghr_confirm.py',
        'rghr_rerank.py','rghr_prefetch.py','rghr_prepare.py','rghr_compare.py','rghr_features.py')]
    paths += [ROOT/'src/bug_localization'/f for f in ('rghr.py','rghr_evidence.py','rghr_graph.py',
           'rghr_final.py','rghr_ground.py','lightweight_hypothesis.py','embeddings.py','report_hypothesis.py')]
    paths.append(ROOT/'configs/experiments/rghr_v1.json')
    return {p.name:sha(p) for p in paths}


def freeze():
    ev=OUT/'evaluation/controlled1_validation.json'
    data=read(ev)
    if (data['selected']!=METHOD or data['reports']!=400 or data['out_of_fold_AB_delta']<=0
            or data['methods'][METHOD]['AB']['macro']<=0):
        raise ValueError('Validation selection was not verified')
    pre=read(OUT/'confirmation_preflight.json')
    if pre['code']!=code() or pre['verified']!=1000:
        raise ValueError('Run the train/validation comparison check')
    cv=OUT/'rerank/controlled1'/METHOD/'validation'
    if not read(cv/'summary.json')['complete_split'] or read(cv/'audit.json')['status']!='passed':
        raise ValueError('Pending development C audit')
    # No labels, post-fix fields, outcomes, or ranks are opened to define membership.
    seen={m['position'] for s in ('train','validation') for m in read(OUT/f'{s}.json')}
    rows=[{k:v for k,v in m.items() if k!='labels_sha256'} for m in read(REF/'selection.json')['samples']
          if m['position'] not in seen]
    if len(rows)!=1294 or sha(REF/'selection.json')!=read(OUT/'selection_audit.json')['reference']:
        raise ValueError('Bad complement')
    save(OUT/'test.json',rows)
    save(LOCK,{'run':RUN,'method':METHOD,'family':'endpoint','code':code(),
               'validation':sha(ev),'validation_abc':sha(cv/'summary.json'),
               'test_sha256':sha(OUT/'test.json'),'bundle':sha(BUNDLE/'manifest.json'),
               'ranking':'fixed B50, v1 AB, Q0 A1+B2 chunks; 0.1 * H50 for test roles, H50 + 0.25 * L * maximum incoming degree weight otherwise',
               'primary':'AB MAP@10, all reports; frozen paired comparison B, AB, ABC with Holm adjustment',
               'policy':'one locked comparison on previously observed corpus; no parameters selected on test'})
    print(sha(LOCK),flush=True)


def check_lock(lock_sha):
    rows=frozen_test(LOCK,lock_sha)
    lock=read(LOCK)
    if (lock['code']!=code() or lock['method']!=METHOD or lock['run']!=RUN
            or sha(BUNDLE/'manifest.json')!=lock['bundle']):
        raise ValueError('Not the frozen implementation')
    return rows


def score(r,g,logic):
    pairs,_=graph_edges(r,g)
    _,_,out,inc=edge_arrays(pairs,r.n)
    support=np.zeros(r.n)
    witnesses={}
    for p,fn,q,gn,line in g['calls']:
        i,j=r.index[p],r.index[q]
        if j>=50 or r.tests[j]:
            continue
        w=1/math.sqrt(1+math.log(out[i])+math.log(inc[j]))
        s=w*logic[j]
        if s>support[j]:
            support[j]=s
            witnesses[j]={'source':p,'caller':fn,'target':q,'callee':gn,'call_line':line,
                          'distance':1,'weight':w,'logic':float(logic[j]),'boost':float(.25*s)}
    adjusted=r.head*(1-.9*r.tests)+.25*support
    result=r.result(r.bounded(adjusted),True)
    traces=[]
    for k,p in enumerate(result['B'],1):
        j=r.index[p]
        if j+1!=k or j in witnesses or r.tests[j]:
            traces.append({'path':p,'before':j+1,'after':k,'role_adjustment':float(-.9*r.head[j]*r.tests[j]),
                           'new_score':float(adjusted[j]),'witness':witnesses.get(j)})
    return result,traces


def prepare(meta):
    name=f"{meta['position']:04d}.json"
    src=ROOT/'results/b_lightweight/20261122_v1/inputs'/name
    saved=read(src)
    if any(saved['sample'][k]!=v for k,v in meta.items()):
        raise ValueError('Invalid baseline ranking')
    r=Ranking(saved)
    g=load_graph(meta['position'])
    if any(g[k]!=v for k,v in meta.items()) or set(g['modules'])!=set(r.paths):
        raise ValueError('Wrong graph snapshot')
    return r,g,sha(src)


def preflight(meta):
    name=f"{meta['position']:04d}.json"
    r,g,_=prepare(meta)
    with np.load(OUT/'features'/name.replace('.json','.npz'),allow_pickle=False) as feat:
        L=np.full(r.n,-np.inf)
        np.maximum.at(L,feat['index'][:,0],feat['scores'][:,3])
    v,_=score(r,g,unit(L))
    prev=read(OUT/'rankings/controlled1'/name)['methods']
    if r.result()!=prev['B0'] or v!=prev[METHOD]:
        raise ValueError(f'Confirmation comparator differs for {name}')
    return 1


def encode(rows):
    # Same query instruction, padding and singleton BF16. Only QL is newly embedded.
    import torch
    config=read(ROOT/'configs/retrieval/cache_20261113/swe_0.6B.json')
    encoder=LocalEmbedder(OUT,config | {'gpu_count':1})
    encoder.close()
    encoder.database=sqlite3.connect(':memory:')
    encoder.database.execute('CREATE TABLE vectors(key TEXT PRIMARY KEY, data BLOB, checksum TEXT)')
    if encoder.identity!=PROTOCOL['hypothesis_query_embedding_identity']:
        raise ValueError('Encoder drift')
    for i,m in enumerate(rows):
        t=time.monotonic()
        name=f"{m['position']:04d}.json"
        target=OUT/'confirmation_logic'/name
        gp=REF/'generation'/name
        gen=read(gp)
        q=read(REF/'hypothesis_query_vectors'/name)
        if (q['generation_sha256']!=sha(gp) or any(gen['sample'][k]!=v for k,v in m.items())):
            raise ValueError('Generation provenance')
        if target.exists():
            if read(target)['generation_sha256']!=sha(gp):
                raise ValueError('Generation changed')
            continue
        row={'meta':m,'generation_sha256':sha(gp),'status':q['status'],'encoder':encoder.fingerprint}
        if gen['generation_error']:
            if q['status']!='failed':
                raise ValueError('Unexpected generation failure')
            save(target,row | {'reason':gen['generation_error']})
            continue
        parsed=parse_hypothesis(gen['raw'],gen['finished'])
        if q['status']!='ok' or parsed!=gen['hypothesis'] or q['query']!='\n'.join(parsed[k] for k in ['context','functionality','logic']):
            raise ValueError('Mismatch with Q0')
        v,info=encoder.query(parsed['logic'])
        save(target,row | {'vector':v.tolist(),'sha256':hashlib.sha256(v.astype('<f4').tobytes()).hexdigest(),
                           'info':info,'seconds':time.monotonic()-t,'vram_mib':torch.cuda.max_memory_allocated()/2**20})
        if i%50==0:
            print('encoded',i+1,flush=True)
    encoder.close()


def retrieve(meta):
    t=time.monotonic()
    n=meta['position']
    name=f'{n:04d}.json'
    dest=RESULT/name
    if dest.exists():
        if sha(dest)!=dest.with_suffix('.sha256').read_text().strip() or read(dest)['meta']!=meta:
            raise ValueError('Changed or incomplete result')
        return
    vf=OUT/'confirmation_logic'/name
    v=read(vf)
    if (v['meta']!=meta or v['generation_sha256']!=sha(REF/'generation'/name)
            or v['encoder']!=digest(PROTOCOL['hypothesis_query_embedding_identity'])):
        raise ValueError('Query mismatched')
    result={'status':v['status'],'meta':meta,'position':n,'logic_sha256':sha(vf)}
    if v['status']=='failed':
        result.update(reason=v['reason'],methods={k:{'B':[],'AB':[],'prior':{}} for k in ('B0',METHOD)})
    else:
        r,g,ref=prepare(meta)
        folder=REF/'assets'/digest([meta['repository'],meta['before_fix_sha']])
        inv=read(folder/'candidates.json')['files']
        if digest(inv)!=g['candidate_sha256'] or set(r.paths)!={x['file_path'] for x in inv}:
            raise ValueError('Candidate change')
        chunks=read(folder/'chunks.json')
        keys,idx=[],[]
        for c in chunks:
            payload=[c[k] for k in ('route','file_path','parent_id','start_byte','end_byte','embedding_text')]
            if c['route']!='blagent_ast' or hashlib.sha256(json.dumps(payload,ensure_ascii=False).encode()).hexdigest()!=c['chunk_id']:
                raise ValueError('Changed AST64 text')
            keys.append(hashlib.sha256(c['embedding_text'].encode()).hexdigest())
            idx.append(r.index[c['file_path']])
        del chunks
        old=read(REF/'hypothesis_query_vectors'/name)
        vec=np.stack([lookup(k) for k in keys])
        norms=np.linalg.norm(vec,axis=1)
        if not np.isfinite(norms).all() or np.max(abs(norms-1))>1e-3:
            raise ValueError('Bad vector store')
        qs=np.stack([array(old,'vector_sha256'),array(v,'sha256')])
        start=time.monotonic()
        scores=vec@qs.T
        mx=np.full((r.n,2),-np.inf)
        np.maximum.at(mx,idx,scores)
        residual=float(np.max(abs(mx[:,0]-(r.h-1))))
        if not np.isfinite(mx).all() or residual>2e-5:
            raise ValueError('Q0 vector check failed')
        candidate,traces=score(r,g,unit(mx[:,1]))
        control=r.result()
        expected=read(BUNDLE/'priors'/name)
        if control['prior']!=expected or control['AB']!=list(expected):
            raise ValueError('B0 replay failed')
        result.update(methods={'B0':control,METHOD:candidate},traces=traces,
                      max_error=residual,source_sha256=ref,graph_sha256=sha(graph_path(n)),
                      chunks=len(keys),ranking_seconds=time.monotonic()-start)
    save(dest,result | {'seconds':time.monotonic()-t})
    dest.with_suffix('.sha256').write_text(sha(dest)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['preflight','freeze','encode','retrieve'])
    ap.add_argument('--lock-sha256')
    ap.add_argument('--workers',type=int,default=6)
    a=ap.parse_args()
    if a.action=='preflight':
        rows=read(OUT/'train.json')+read(OUT/'validation.json')
        with ProcessPoolExecutor(a.workers) as pool:
            checked=sum(pool.map(preflight,rows))
        save(OUT/'confirmation_preflight.json',{'code':code(),'verified':checked})
        print('Verified',checked)
    elif a.action=='freeze':
        freeze()
    else:
        rows=check_lock(a.lock_sha256)
        save(RESULT/'protocol.json',{'family':'endpoint','code':code(),'methods':[METHOD],'config':CFG,'lock':a.lock_sha256})
        if a.action=='encode':
            encode(rows)
        else:
            with ProcessPoolExecutor(a.workers) as pool:
                for i,_ in enumerate(pool.map(retrieve,rows)):
                    if i%20==0 or i+1==len(rows):
                        print('retrieved',i+1,flush=True)
