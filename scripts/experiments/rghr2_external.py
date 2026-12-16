"""Build external features only. Canonical SWE and report caches stay read-only."""
import argparse
import gzip
import hashlib
import io
import json
import sqlite3
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from rghr2_data import (ROOT, REF, OUT, BB, EXTERNAL, check, ident, read, sha,
                        save, seal, manifest, generation, digest)
from bug_localization.aggregation import aggregate_chunk_scores
from bug_localization.ast_chunking import RoutingChunkCache
from bug_localization.bm25 import collect_files
from bug_localization.embeddings import LocalEmbedder
from bug_localization.lightweight_hypothesis import anchors, definitions
from bug_localization.rghr_graph import parse_source, resolve_snapshot
from bug_localization.snapshot import get_snapshot

P = read(REF/'paired_protocol.json')
CODE = digest(P['code_embedding_identity'])
QUERY = digest(P['hypothesis_query_embedding_identity'])
CONFIG = read(ROOT/'configs/retrieval/cache_20261113/swe_0.6B.json')
BASE = read(ROOT/'configs/retrieval/lca/py/bm25.json')

@lru_cache(maxsize=1)
def old_db():
    dbs=[]
    for key, identity in [(CODE,'code_embedding_identity'),(QUERY,'hypothesis_query_embedding_identity')]:
        folder=ROOT/'cache/embeddings'/key
        check(read(folder/'model.json')==P[identity], 'Encoder mismatch')
        db=sqlite3.connect((folder/'vectors.sqlite3').resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
        db.execute('PRAGMA mmap_size=26843545600')
        dbs.append(db)
    return dbs

@lru_cache(maxsize=60000)
def old(key):
    for i,db in enumerate(old_db()):
        row=db.execute('SELECT data,checksum FROM vectors WHERE key=?',(key,)).fetchone()
        if row:
            check(hashlib.sha256(row[0]).hexdigest()==row[1],'Vector checksum')
            return np.frombuffer(row[0],dtype='<f4'),i
    return None,2

def vectors(encoder,texts):
    results,misses=[],{}
    counts=[0]*3
    for i,t in enumerate(texts):
        v,k=old(hashlib.sha256(t.encode()).hexdigest())
        counts[k]+=1
        if v is None: misses[i]=t
        results.append(v)
    if misses:
        for i,v in zip(misses,encoder.encode(list(misses.values()))):results[i]=v
    mat=np.stack(results)
    check(mat.shape==(len(texts),1024) and np.max(np.abs(np.linalg.norm(mat,axis=1)-1))<1e-3,'Invalid vectors')
    return mat,counts

def chunks_for(cache, doc):
    # Use an old shard only when the exact file already exists. Misses stay under OUT.
    key={'file_path':doc['file_path'],'source_sha256':doc['sha256'],'route':'blagent_ast','identity':cache.ast.identity}
    own=cache.ast.folder
    prior=ROOT/'cache/chunks'/own.name
    if (prior/(digest(key)+'.json')).is_file():
        cache.ast.folder=prior
    try:
        return cache.get(doc,'blagent_ast')[0]
    finally:
        cache.ast.folder=own

def ranking(chunks,scores):
    items=[dict(file_path=c['file_path'],chunk_id=c['chunk_id'],cosine_similarity=float(v)) for c,v in zip(chunks,scores)]
    return [{**r,'score':1.+r['score']} for r in aggregate_chunk_scores(items,.1)['max']]

def folder(split,m):
    return OUT/'external'/ident(split,m)

def build(split,m,enc,cache):
    t=time.monotonic()
    root=folder(split,m)
    info=root/'receipt.json'
    gen=generation(split,m)
    if info.exists():
        receipt=read(info)
        check(receipt['meta']==m and receipt['gen']==sha(gen) and all(sha(root/f)==h for f,h in receipt['files'].items()),'Assets changed')
        return 'cached'
    g=read(gen)
    check(g['status']=='ok' and g['payload']['original_report']==m['body'],'External input')
    repo,commit=m['repository'],m['before_fix_sha']
    if split=='lca':
        source,sm=get_snapshot(ROOT,repo,commit,source_provider='lca_git',source_dataset='lca_py_formatted')
        base=BASE
    else:
        check((ROOT/'repos'/repo/commit/'snapshot.json').exists(),'Missing local snapshot')
        source,sm=get_snapshot(ROOT,repo,commit)
        base=read(BB/'protocol.json')['base']
    docs,_=collect_files(source,sm,base)
    chunks=[c for d in docs for c in chunks_for(cache,d)]
    check(len({c['chunk_id'] for c in chunks})==len(chunks),'Duplicate chunk')
    files={d['file_path']:d['sha256'] for d in docs}
    spans=[(c['file_path'],c['start_line'],c['end_line']) for c in chunks]
    matrix,reuse=vectors(enc,[c['embedding_text'] for c in chunks])
    query=[m['body'],g['query'],g['hypothesis']['functionality'],g['hypothesis']['logic']]
    sims=[]
    qtokens=[]
    for q in query:
        vec,stats=enc.query(q)
        sims.append((matrix@vec)/(np.linalg.norm(matrix,axis=1)*np.linalg.norm(vec)))
        qtokens.append([stats['original_tokens'],stats['used_tokens']])
    residual=None
    if split=='bb':
        record=BB/'inputs'/f"{m['position']:04d}.json"
        check(sha(record)==record.with_suffix('.sha256').read_text().strip(),'BB rank checksum')
        x=read(record)
        check(x['repository']==repo and x['before_fix_sha']==commit and x['position']==m['position']
              and x['status']=='ok' and x['file_count']==len(files) and x['chunk_count']==len(chunks),'BB snapshot')
        check(hashlib.sha256(matrix.astype('<f4').tobytes()).hexdigest()==x['code_vectors_sha256'],'BB matrix')
        a,b=x['a'],x['b']
        lookup={c['chunk_id']:i for i,c in enumerate(chunks)}
        residual=max(abs(float(sims[col][lookup[r['best_chunk_id']]])+1-r['score'])
                     for col,rows in enumerate((a,b)) for r in rows)
        check(residual<2e-5,f'BB max disagreement {residual}')
    else:
        a,b=[ranking(chunks,s) for s in sims[:2]]
    ids={r['file_path']:i for i,r in enumerate(b)}
    check(set(ids)==set(files) and len(ids)==len(b),'External B coverage')
    idx=np.array([(ids[p],u,v) for p,u,v in spans],np.int32)
    scores=np.stack([sims[1],sims[0],sims[2],sims[3],sims[1]],axis=1)
    for k,order in enumerate((b,a)):
        mv=np.full(len(ids),-np.inf)
        np.maximum.at(mv,idx[:,0],scores[:,k])
        check(max(abs(v['score']-1-mv[ids[v['file_path']]]) for v in order)<2e-5,'File max drift')
    pool={r['file_path'] for rows in (a,b) for r in rows[:50]}
    symbols={d['file_path']:definitions(d['content']) for d in docs if d['file_path'] in pool}
    anchor,_=anchors(m['body'],symbols)
    save(root/'base.json',dict(a=a,b=b,anchor=anchor,sample=m,inventory=files))
    buf=io.BytesIO()
    np.savez_compressed(buf,index=idx,scores=scores)
    seal(root/'views.npz',buf.getvalue())
    # Save only the possible C input blocks, using the same A1 then Q0 deduplication.
    group={r['file_path']:r for r in a}
    selected=set()
    for row in b:
        p=row['file_path']
        if p in pool:
            selected.update(list(dict.fromkeys(group[p]['top_chunk_ids'][:1]+row['top_chunk_ids']))[:3])
    save(root/'blocks.json',{c['chunk_id']:c for c in chunks if c['chunk_id'] in selected})
    graph=resolve_snapshot({d['file_path']:parse_source(d['content'].encode()) for d in docs if d['file_path'].endswith('.py')})
    graph.update({k:m[k] for k in ('repository','position','before_fix_sha')})
    seal(root/'graph.gz',gzip.compress(json.dumps(graph,separators=(',',':')).encode(),compresslevel=2,mtime=0))
    elapsed=time.monotonic()-t
    save(info,dict(meta=m,gen=sha(gen),files={f:sha(root/f) for f in ('base.json','views.npz','graph.gz','blocks.json')},
                   query_identity=enc.fingerprint,code_identity=CODE,seconds=elapsed,chunks=len(chunks),nfiles=len(files),
                   queries=qtokens,reuse=reuse,historical_max_residual=residual,parser_errors=len(graph['parse_errors']),
                   snapshot=sha(source.parent/'snapshot.json')))
    return (round(elapsed,2),len(files),len(chunks),reuse)

def run(split,limit):
    root=OUT/'external_encoder'/split
    model=root/CONFIG['model_path']
    model.parent.mkdir(parents=True,exist_ok=True)
    if not model.exists(): model.symlink_to((ROOT/CONFIG['model_path']).resolve(),target_is_directory=True)
    enc=LocalEmbedder(root,CONFIG | {'gpu_count':1})
    check(enc.fingerprint==QUERY,'singleton model')
    cache=RoutingChunkCache(root,enc.tokenizer,CONFIG,CODE)
    try:
        for i,m in enumerate(manifest(split)[:limit],1):
            print(split,i,m['position'],build(split,m,enc,cache),flush=True)
    finally:
        enc.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=EXTERNAL)
    p.add_argument('--limit',type=int)
    opt=p.parse_args()
    run(opt.split,opt.limit)
