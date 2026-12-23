"""Deduplicated immutable embedding shards. Query encoding is always fresh on S3."""
import argparse
from collections import Counter
from contextlib import closing, ExitStack
from io import BytesIO
from time import time, perf_counter
import numpy as np

from hyrer.config import ROOT, read_json
from hyrer.retrieval.chunking import PREFIX_MODES
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.embeddings import LocalEmbedder, digest
from .chunks import fingerprint, load_chunks, render, STORE
from .common import CFG, WORK, SPLITS, check, save, sha, reports, receipt, atomic
from .legacy import sources, readonly, checked

BASE=WORK/'vectors'
SHARD=2048


def folder(mode,split):
    return BASE/mode/split


def matrix_file(target, vectors):
    stream=BytesIO()
    np.save(stream,vectors,allow_pickle=False)
    data=stream.getvalue()
    atomic(target,data)
    return sha(data)


def previous(mode, split):
    if mode=='S3' and split!='ghrb':
        return SPLITS[:SPLITS.index(split)]
    return ()


def read_shards(mode, split, *, include=True, arrays=True):
    keys,blocks={},[]
    for name in (*previous(mode,split), *((split,) if include else ())):
        base=folder(mode,name)
        done=read_json(base/'complete.json')
        check(done['partition']==fingerprint and done['config_sha256']==digest(CFG)
              and (done['mode'],done['split'])==(mode,name),base)
        for item in done['shards']:
            meta=base/item['file']
            check(sha256_file(meta)==item['sha256'],meta)
            record=read_json(meta)
            block=base/record['matrix']
            if arrays:
                check(sha256_file(block)==record['sha256'],block)
                vectors=np.load(block,allow_pickle=False,mmap_mode='r')
                check(vectors.shape==(len(record['keys']),1024) and vectors.dtype==np.float32,block)
                blocks.append(vectors)
            for key in record['keys']:
                check(key not in keys, key)
                keys[key]=len(keys)
    return keys, np.concatenate(blocks) if blocks else None


def collect(mode, split):
    # S0 through S2 only index files present on the fixed SWE test snapshots.
    if mode=='S3':
        files=read_json(WORK/'inventory'/f'files-{split}.json.gz')
    else:
        check(split=='test','Only the registered structural comparison is enabled')
        files=sorted({key for row in reports(split) for key in row['files'].values()})
    known,_=read_shards(mode,split,include=False,arrays=False)
    texts={}
    for i,key in enumerate(files,1):
        for c in load_chunks(key):
            text=render(c,mode)['index_text']
            h=sha(text.encode())
            if h not in known:
                texts.setdefault(h,(c['s3_token_count'],text))
        if i%5000==0 or i==len(files):
            print('collect',mode,split,i,'/',len(files),'unique new texts',len(texts),flush=True)
    return texts


def encode_queries(encoder, split):
    meta,vecs,elapsed=[],[],[]
    for row in reports(split):
        start=perf_counter()
        vector,info=encoder.query(row['report'],use_cache=False)
        elapsed.append(perf_counter()-start)
        vecs.append(vector)
        meta.append(dict(dataset_row=row['dataset_row'],query_sha256=row['query_sha256'],**info))
    dest=folder('S3',split)
    checksum=matrix_file(dest/'queries.npy',np.stack(vecs))
    save(dest/'queries.json.gz',dict(rows=meta,seconds=elapsed,matrix_sha256=checksum,
                                   model=encoder.fingerprint,config=digest(CFG)))
    return len(meta),sum(elapsed)


def queries(split):
    base=folder('S3',split)
    row=read_json(base/'queries.json.gz')
    check(row['matrix_sha256']==sha256_file(base/'queries.npy') and row['config']==digest(CFG),'queries')
    data=np.load(base/'queries.npy',allow_pickle=False)
    return {r['dataset_row']:(r,vector) for r,vector in zip(row['rows'],data,strict=True)}


def write_shard(encoder, stores, base, ix, keys, texts, context):
    meta=base/f'{ix:05d}.json.gz'
    block=base/f'{ix:05d}.npy'
    if meta.exists():
        existing=read_json(meta)
        check(existing['keys']==keys and existing['context']==context and
              sha256_file(block)==existing['sha256'],meta)
        return existing['origins'],meta,existing['seconds']
    start=perf_counter()
    origins=[]
    missing=[]
    matrix=np.empty((len(keys),encoder.dimension),dtype='<f4')
    for i,key in enumerate(keys):
        for label,con in stores:
            row=con.execute('SELECT data,checksum FROM vectors WHERE key=?',(key,)).fetchone()
            if row is not None:
                matrix[i]=checked(row)
                origins.append(label)
                break
        else:
            origins.append('fresh')
            missing.append(i)
    batch=encoder.config['embedding_batch_size']
    for j in range(0,len(missing),batch):
        loc=missing[j:j+batch]
        matrix[loc]=encoder._encode_batch([texts[keys[k]][1] for k in loc])
    checksum=matrix_file(block,matrix)
    seconds=perf_counter()-start
    save(meta,dict(context=context,keys=keys,matrix=block.name,sha256=checksum,
                   origins=origins,seconds=seconds))
    return origins,meta,seconds


def build(mode, split):
    started=time()
    base=folder(mode,split)
    if (base/'complete.json').is_file():
        read_shards(mode,split)
        print('Verified complete',base,flush=True)
        return
    check(read_json(STORE/f'{split}.json')['fingerprint']==fingerprint,split)
    texts=collect(mode,split)
    ordered=sorted(texts,key=lambda k:(texts[k][0],k))
    print('Encoding',mode,split,len(ordered),flush=True)
    with ExitStack() as stack:
        import torch
        torch.cuda.reset_peak_memory_stats()
        encoder=stack.enter_context(closing(LocalEmbedder(ROOT,CFG['retrieval'])))
        stores=[]
        if mode=='S3':
            # SWE used the two-device cache, Java the single-device one.
            paths=list(sources(encoder.identity))
            if split!='ghrb':
                paths.reverse()
            for path in paths:
                stores.append((path.name,stack.enter_context(closing(readonly(path/'vectors.sqlite3')))))
        context=digest([fingerprint,mode,split,encoder.identity,[k for k,_ in stores],SHARD])
        counts=Counter()
        shards=[]
        for ix,start in enumerate(range(0,len(ordered),SHARD)):
            keys=ordered[start:start+SHARD]
            origins,meta,seconds=write_shard(encoder,stores,base,ix,keys,texts,context)
            counts.update(origins)
            shards.append(dict(file=meta.name,sha256=sha256_file(meta),seconds=seconds))
            if ix%5==0 or start+SHARD>=len(ordered):
                print(mode,split,sum(counts.values()),'/',len(ordered),dict(counts),round(time()-started,1),flush=True)
        n,qseconds=encode_queries(encoder,split) if mode=='S3' else (0,0)
        save(base/'complete.json',receipt(started,mode=mode,split=split,shards=shards,
             partition=fingerprint,encoder=encoder.identity,context=context,origins=dict(counts),
             success=len(ordered),failed=0,query_count=n,query_seconds=qseconds,
             peak_allocated=torch.cuda.max_memory_allocated(),peak_reserved=torch.cuda.max_memory_reserved()))
        print('Complete',mode,split,len(ordered),n,round(time()-started,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=PREFIX_MODES)
    p.add_argument('split',choices=SPLITS)
    options=p.parse_args()
    build(options.mode,options.split)
