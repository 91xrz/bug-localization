"""Align verified S3 query and source vectors by content, then fill only missing test texts."""
import argparse
from contextlib import ExitStack, closing

import numpy as np

from hyrer.config import ROOT, read_json
from hyrer.retrieval.embeddings import LocalEmbedder, digest
from hyrer.single.common import CFG, check, save, sha
from hyrer.single.legacy import checked, readonly, sources
from hyrer.single.vectors import folder, matrix_file, queries, read_shards

from . import BASE, PARTS
from .encode import inputs


def write(part, vectors, identity, inputs_hash, hits):
    target = BASE/'qwen'/part
    checksum = matrix_file(target/'000000.npy', vectors)
    save(target/'complete.json', dict(model='qwen', identity=identity, inputs=inputs_hash,
         count=len(vectors), reused=hits, fresh=len(vectors)-hits,
         shards=[dict(offset=0, count=len(vectors), sha256=checksum)]))
    print('qwen', part, 'vectors', len(vectors), 'reused', hits, 'fresh', len(vectors)-hits, flush=True)


def collect_queries(identity):
    saved = queries('test')
    prompt = 'Instruct: ' + CFG['retrieval']['query_instruction'] + '\nQuery: '
    matrix = []
    fingerprint, n, bodies = inputs('queries')
    for ref, body in zip(read_json(BASE/'queries.json.gz'), bodies, strict=True):
        meta, v = saved[ref['row']]
        check(meta['embedding_text'] == prompt + body, ref['row'])
        matrix.append(v)
    check(len(saved) == len(matrix) == n, 'Query count')
    write('queries', np.stack(matrix), identity, fingerprint, n)


def collect_documents(identity, part, fill):
    fingerprint, n, texts = inputs(part)
    keys = [sha(text.encode()) for text in texts]
    check(len(keys) == n and digest(keys) == read_json(BASE/part/'complete.json')['keys'], part)
    if part == 'source':
        mapping, vectors = read_shards('S3', 'test')
        write(part, vectors[[mapping[k] for k in keys]], identity, fingerprint, n)
        return
    matrix = np.empty((n, identity['dimension']), np.float32)
    with ExitStack() as stack:
        stores = [stack.enter_context(closing(readonly(p/'vectors.sqlite3')))
                  for p in reversed(list(sources(identity)))]
        missing = []
        for i, key in enumerate(keys):
            for con in stores:
                row = con.execute('SELECT data,checksum FROM vectors WHERE key=?', (key,)).fetchone()
                if row is not None:
                    matrix[i] = checked(row)
                    break
            else:
                missing.append(i)
        print(part, 'missing', len(missing), flush=True)
        if missing:
            check(fill, 'Re-run qwen tests --fill on a GPU for missing embeddings')
            encoder = stack.enter_context(closing(LocalEmbedder(ROOT, CFG['retrieval'])))
            check(encoder.identity == identity, 'S3 encoder mismatch')
            absent = set(missing)
            remaining = [text for i, text in enumerate(inputs(part)[2]) if i in absent]
            matrix[missing] = encoder.encode(remaining)
    write(part, matrix, identity, fingerprint, n-len(missing))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('parts', nargs='+', choices=('queries', *PARTS))
    p.add_argument('--fill', action='store_true')
    args = p.parse_args()
    encoder_id = read_json(folder('S3', 'test')/'complete.json')['encoder']
    for split in ('train', 'validation', 'test'):
        check(read_json(folder('S3', split)/'complete.json')['encoder'] == encoder_id, split)
    for name in args.parts:
        if name == 'queries':
            collect_queries(encoder_id)
        else:
            collect_documents(encoder_id, name, args.fill)
