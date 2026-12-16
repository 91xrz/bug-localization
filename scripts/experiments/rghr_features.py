"""Exact CPU scoring of all historical AST64 chunks with independent query vectors."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
import sqlite3
import time
import numpy as np

from rghr_prepare import ROOT, REF, OUT, read, save, sha
from bug_localization.embeddings import digest
from bug_localization.lightweight_hypothesis import definitions

PROTOCOL = read(REF/'paired_protocol.json')
CODE = PROTOCOL['code_embedding_identity']
DB = ROOT/'cache/embeddings'/digest(CODE)
if read(DB/'model.json') != CODE:
    raise ValueError('Wrong code vector store')


@lru_cache(maxsize=1)
def database():
    con = sqlite3.connect(f'file:{DB}/vectors.sqlite3?mode=ro&immutable=1', uri=True)
    con.execute('pragma mmap_size=26843545600')
    return con


@lru_cache(maxsize=120000)
def lookup(key):
    row = database().execute('SELECT data,checksum FROM vectors WHERE key=?',(key,)).fetchone()
    if row is None or hashlib.sha256(row[0]).hexdigest() != row[1]:
        raise ValueError('Missing or corrupt code vector '+key)
    return np.frombuffer(row[0],dtype='<f4')


def array(row, field):
    a = np.asarray(row['vector'],dtype='<f4')
    if (hashlib.sha256(a.tobytes()).hexdigest() != row[field] or a.shape != (1024,)
            or not np.isfinite(a).all() or abs(np.linalg.norm(a)-1)>1e-3):
        raise ValueError('Invalid query vector')
    return a


def process(meta):
    t = time.monotonic()
    n = meta['position']
    name = f'{n:04d}.json'
    feature = OUT/'features'/f'{n:04d}.npz'
    receipt = feature.with_suffix('.json')
    vf = OUT/'views'/name
    if receipt.exists():
        check = read(receipt)
        if check['meta'] != meta or check['npz'] != sha(feature) or check['views'] != sha(vf):
            raise ValueError('Changed feature file or input')
        return n, 'cached'
    views = read(vf)
    old = read(REF/'hypothesis_query_vectors'/name)
    if (views['query_sha256'] != sha(REF/'hypothesis_query_vectors'/name)
            or views['encoder'] != digest(PROTOCOL['hypothesis_query_embedding_identity'])
            or any(old['sample'][k]!=v for k,v in meta.items())):
        raise ValueError('Unexpected query identity')
    qs = np.stack([array(old,'vector_sha256')] + [array(views['views'][k],'sha256') for k in ('C','F','L','FL')])
    folder = REF/'assets'/digest([meta['repository'],meta['before_fix_sha']])
    files = {r['file_path']:r['sha256'] for r in read(folder/'candidates.json')['files']}
    past = ROOT/'results/b_lightweight/20261122_v1/inputs'/name
    saved = read(past)
    if any(saved['sample'][k]!=v for k,v in meta.items()):
        raise ValueError('Reference ranking identity')
    paths = [r['file_path'] for r in saved['b']]
    ids = {p:i for i,p in enumerate(paths)}
    if files.keys()!=ids.keys() or len(ids)!=len(paths):
        raise ValueError('Candidate universe mismatch')
    chunks = read(folder/'chunks.json')
    pieces, lines, keys, chunk_ids = defaultdict(list), [], [], []
    for c in chunks:
        p = c['file_path']
        check = hashlib.sha256(json.dumps([c['route'],p,c['parent_id'],c['start_byte'],c['end_byte'],
                                           c['embedding_text']],ensure_ascii=False).encode()).hexdigest()
        if c['chunk_id'] != check or c['route']!='blagent_ast':
            raise ValueError('Chunk identity mismatch')
        pieces[p].append(c['code'])
        lines.append((ids[p],c['start_line'],c['end_line']))
        keys.append(hashlib.sha256(c['embedding_text'].encode()).hexdigest())
        chunk_ids.append(check)
    del chunks
    if pieces.keys()!=files.keys() or len(set(chunk_ids))!=len(chunk_ids):
        raise ValueError('Inventory incomplete')
    symbols = []
    for p in paths:
        raw = ''.join(pieces[p]).encode()
        if hashlib.sha256(raw).hexdigest()!=files[p]:
            raw = b'\xef\xbb\xbf'+raw
            if hashlib.sha256(raw).hexdigest()!=files[p]:
                raise ValueError(f'Chunk source differs {n} {p}')
        symbols.append(sorted(definitions(raw.decode())))
    del pieces
    inventory_seconds = time.monotonic()-t
    idx = np.array(lines,dtype=np.int32)
    vectors = np.stack([lookup(key) for key in keys])
    norms = np.linalg.norm(vectors,axis=1)
    if not np.isfinite(norms).all() or np.max(np.abs(norms-1))>1e-3:
        raise ValueError('Vector norms')
    start = time.monotonic()
    scores = vectors @ qs.T
    seconds = time.monotonic()-start
    fm = np.full(len(ids), -np.inf)
    np.maximum.at(fm,idx[:,0], scores[:,0])
    error = np.max(np.abs(fm - np.array([r['score']-1 for r in saved['b']])))
    if error>2e-5:
        raise ValueError(f'Saved H0 Max differs: {n} {error}')
    tmp = feature.with_suffix(f'.{os.getpid()}.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f, index=idx, scores=scores, ids=np.array(chunk_ids,dtype='S64'),
                            symbols=np.asarray(json.dumps(symbols,separators=(',',':')).encode()))
    if not feature.exists():
        os.link(tmp,feature)
    elif sha(tmp)!=sha(feature):
        raise ValueError('Interrupted feature conflict')
    tmp.unlink()
    info = {'meta':meta,'views':sha(vf),'reference':sha(past),'chunks':len(idx),'files':len(ids),
            'npz':sha(feature),'max_error':float(error),'seconds':time.monotonic()-t,
            'inventory_seconds':inventory_seconds,'dot_seconds':seconds,'bytes':feature.stat().st_size}
    save(receipt,info)
    return n, round(info['seconds'],3),error


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split', nargs='+', choices=['pilot','train','validation'])
    ap.add_argument('--workers',type=int,default=6)
    ap.add_argument('--limit', type=int)
    args=ap.parse_args()
    (OUT/'features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        for split in args.split:
            p=OUT/f'{split}.json'
            if sha(p)!=read(OUT/'selection_audit.json')[split]:
                raise ValueError('Selection drift')
            for i, res in enumerate(pool.map(process,read(p)[:args.limit])):
                if len(res)>2 or i%25==0:
                    print(split,i+1,*res,flush=True)
