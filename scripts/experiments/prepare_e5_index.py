"""Build a read-only-to-inference flat index per pre-fix SWE snapshot from pinned AST64 vectors."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import time

import numpy as np

from prepare_shared_lora import ROOT, REF, checked, read, require, save, sha
from prepare_frozen_abc import AB_PROTOCOL
from run_current_abc import BUNDLE, registration, source_json, verify
from rghr_rerank import seal, sealed
from bug_localization.embeddings import digest
from bug_localization.lightweight_hypothesis import definitions
from bug_localization.swe_protocol import SWEProtocol

OUT = ROOT / '.runtime/e5-inference-v1'
INDEX = OUT / 'index'
SOURCE = 'd0c3cc5c80033ba2ce6947b0af8bb349060d1ec7886e2fa0db448b0d5eb3082b'
FIELDS = ('chunk_id', 'file_path', 'embedding_text', 'start_line', 'end_line')


def inventory():
    manifest = verify(registration())
    sources = checked(REF / 'S0/samples.json', read(AB_PROTOCOL)['source_samples_sha256']['S0'])
    groups = {}
    for row in SWEProtocol().reports('test'):
        pos = row['position']
        src = sources[pos-1]
        require(all(src[k] == v for k, v in row.items()), 'Unpaired snapshot')
        key = digest([row['repository'], row['before_fix_sha']])
        require(src['assets'] == 'assets/' + key, 'Wrong snapshot folder')
        group = groups.setdefault(key, dict(key=key, files=src['candidate_fingerprint'], reports={}))
        require(group['files'] == src['candidate_fingerprint'], 'Inconsistent snapshot')
        group['reports'][str(pos)] = manifest[f'retrieval/{pos:04d}.json.gz']
    return groups


@lru_cache(maxsize=1)
def vectors():
    source = checked(REF / 'protocol.json', SOURCE)['embedding']
    folder = ROOT / 'cache/embeddings' / source['fingerprint']
    require(digest(source['identity']) == source['fingerprint']
            and read(folder / 'model.json') == source['identity'], 'Changed embedding identity')
    db = sqlite3.connect((folder / 'vectors.sqlite3').as_uri() + '?mode=ro', uri=True)
    db.execute('PRAGMA mmap_size=34359738368')
    return db


def verify_chunks(folder, group):
    candidates = read(folder / 'candidates.json')['files']
    require(digest(candidates) == group['files'], 'Changed candidate file hashes')
    chunks = read(folder / 'chunks.json')
    by_file = defaultdict(list)
    codes = defaultdict(list)
    for chunk in chunks:
        path = chunk['file_path']
        payload = [chunk[k] for k in ('route', 'file_path', 'parent_id', 'start_byte',
                                      'end_byte', 'embedding_text')]
        require(chunk['route'] == 'blagent_ast' and digest(payload) == chunk['chunk_id'],
                'Invalid chunk identity')
        by_file[path].append(chunk['chunk_id'])
        codes[path].append(chunk['code'])
    symbols = {}
    for item in candidates:
        path = item['file_path']
        raw = ''.join(codes[path]).encode()
        if hashlib.sha256(raw).hexdigest() != item['sha256']:
            raw = b'\xef\xbb\xbf' + raw
        require(hashlib.sha256(raw).hexdigest() == item['sha256'], f'Wrong pre-fix content {path}')
        symbols[path] = sorted(definitions(raw.decode()))
    require(symbols.keys() == by_file.keys(), 'Missing candidate files')
    for pos, checksum in group['reports'].items():
        source = BUNDLE / f'retrieval/{int(pos):04d}.json.gz'
        require(sha(source) == checksum, 'Changed frozen retrieval source')
        frozen = source_json(source)
        expected = {p: sorted(r[0] for r in rows) for p, rows in frozen['scores'].items()}
        require({p: sorted(ids) for p, ids in by_file.items()} == expected
                and all(symbols[p] == v for p, v in frozen.get('symbols', {}).items()),
                'Wrong chunk inventory or symbols')
    return dict(docs=[{k: c[k] for k in FIELDS} for c in chunks], symbols=symbols)


def matrix_for(docs):
    db = vectors()
    matrix = np.empty((len(docs), 1024), dtype='<f4')
    for i, doc in enumerate(docs):
        key = hashlib.sha256(doc['embedding_text'].encode()).hexdigest()
        row = db.execute('SELECT data, checksum FROM vectors WHERE key=?', (key,)).fetchone()
        require(row is not None and hashlib.sha256(row[0]).hexdigest() == row[1],
                f'Invalid code vector {key}')
        matrix[i] = np.frombuffer(row[0], dtype='<f4')
    require(np.isfinite(matrix).all() and np.max(np.abs(np.linalg.norm(matrix, axis=1)-1)) < 1e-3,
            'Invalid code vector norms')
    return matrix


def build(group):
    key = group['key']
    meta, data, receipt = (INDEX / (key + ext) for ext in ('.json.gz', '.npy', '.json'))
    identity = dict(group=group, code=sha(Path(__file__)), cache=SOURCE)
    if receipt.exists():
        record = sealed(receipt)
        require(record['identity'] == identity and record['meta'] == sha(meta)
                and record['vectors'] == sha(data), 'Stale or damaged index')
    else:
        start = time.perf_counter()
        contents = verify_chunks(REF / 'assets' / key, group)
        matrix = matrix_for(contents['docs'])
        raw = json.dumps(contents, ensure_ascii=False, separators=(',', ':')).encode()
        meta.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
        np.save(data, matrix, allow_pickle=False)
        seal(receipt, dict(identity=identity, meta=sha(meta), vectors=sha(data), chunks=len(matrix),
                           files=len(contents['symbols']), seconds=time.perf_counter()-start))
    return key, sha(receipt)


def load_index(key, checksums):
    path = INDEX / (key + '.json')
    require(sha(path) == checksums[key], 'Index receipt changed')
    receipt = sealed(path)
    meta, data = (INDEX / (key + ext) for ext in ('.json.gz', '.npy'))
    require(receipt['meta'] == sha(meta) and receipt['vectors'] == sha(data)
            and receipt['identity']['group']['key'] == key, 'Index checksum mismatch')
    contents = source_json(meta)
    matrix = np.load(data, allow_pickle=False)
    require(matrix.shape == (len(contents['docs']), 1024), 'Index shape mismatch')
    return dict(**contents, matrix=matrix, norms=np.linalg.norm(matrix, axis=1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=6)
    args = p.parse_args()
    groups = inventory()
    INDEX.mkdir(exist_ok=True, parents=True)
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        checksums = {}
        for i, (key, checksum) in enumerate(pool.map(build, groups.values()), 1):
            checksums[key] = checksum
            if i == 1 or i % 25 == 0 or i == len(groups):
                print(i, '/', len(groups), round(time.monotonic()-start, 2), flush=True)
    require(checksums.keys() == groups.keys(), 'Incomplete index set')
    save(OUT / 'indices.json', checksums)


if __name__ == '__main__':
    main()
