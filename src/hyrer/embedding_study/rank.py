"""Score every file exactly once, using the same file scores for both test policies."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from time import monotonic

import numpy as np

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from hyrer.retrieval.vector import ExactCosineIndex
from hyrer.single.chunks import fingerprint
from hyrer.single.common import check, save
from hyrer.single.retrieve import identity

from . import BASE, MODELS, PARTS
from .corpus import frozen_rows
from .encode import inputs, prefix


def vectors(model, part):
    folder = BASE/model/part
    meta = read_json(folder/'complete.json')
    key, n, _ = inputs(part)
    check(meta['model'] == model and meta['inputs'] == key and meta['count'] == n, folder)
    if model != 'qwen':
        context = digest([meta['identity'], part, key, prefix(model, part)])
        check(context == meta['context'], folder)
    matrix = np.empty((n, 768 if model == 'nomic' else 1024), dtype=np.float32)
    offset = 0
    for shard in meta['shards']:
        path = folder/f'{offset:06d}.npy'
        check(shard['offset'] == offset and sha256_file(path) == shard['sha256'], path)
        if model != 'qwen':
            check(shard['context'] == context, path)
        block = np.load(path, allow_pickle=False, mmap_mode='r')
        end = offset+shard['count']
        check(block.dtype == np.float32 and block.shape == matrix[offset:end].shape, path)
        check(np.all(abs(np.linalg.norm(block, axis=1)-1) < 1e-3), path)
        matrix[offset:end] = block
        offset = end
    check(offset == n, folder)
    return matrix, meta['identity']


def catalog(part, rows):
    folder = BASE/part
    meta = read_json(folder/'complete.json')
    path = folder/'catalog.json.gz'
    check(meta['partition'] == fingerprint and meta['catalog'] == sha256_file(path), path)
    data = read_json(path)
    snapshots, docs = data['snapshots'], data['catalog']
    check(len(snapshots) == len(rows) and all(docs.values()), part)
    check(all(0 <= i < meta['count'] for ids in docs.values() for i in ids), part)
    for row in rows:
        files = snapshots[str(row['dataset_row'])]
        if part == 'source':
            check(files == row['files'] and not any(map(test_role, files)), row['dataset_row'])
        else:
            check(set(files) == set(row['excluded']) and all(map(test_role, files)), row['dataset_row'])
    return snapshots, docs


def file_max(files, docs, matrix, query):
    if not files:
        return {}
    spans = [docs[k] for k in files.values()]
    indices = np.fromiter(chain.from_iterable(spans), dtype=np.int64)
    scores = ExactCosineIndex(matrix[indices]).score(query)
    start = np.cumsum([0] + list(map(len, spans[:-1])))
    maxima = np.maximum.reduceat(scores, start)
    return dict(zip(files, maxima.tolist(), strict=True))


def policies(source, tests):
    check(source.keys().isdisjoint(tests), 'Overlapping file sets')
    scores = source | tests
    ranked = sorted(scores, key=lambda path: (-scores[path], path))
    return dict(keep=ranked[:50], exclude=[p for p in ranked if p in source][:50])


def compare_reference(row, source, expected):
    path = ROOT/'artifacts/s3-reference/raw'/f"{row['dataset_row']:04d}.json.gz"
    check(sha256_file(path) == expected, path)
    ref = read_json(path)
    full = [[p, source[p]] for p in sorted(source, key=lambda p: (-source[p], p))]
    check(ref['identity'] == identity(row) and ref['rankings']['max'] == full, path)


def rank(model, workers, verify_qwen):
    t0 = monotonic()
    rows = frozen_rows()
    queries, encoder = vectors(model, 'queries')
    check([r['row'] for r in read_json(BASE/'queries.json.gz')] ==
          [r['dataset_row'] for r in rows], 'Query order')
    stores = []
    for part in PARTS:
        snapshots, docs = catalog(part, rows)
        matrix, identifier = vectors(model, part)
        check(encoder == identifier, model)
        stores.append((snapshots, docs, matrix))
    reference = {}
    if model == 'qwen' and verify_qwen:
        meta = read_json(ROOT/'artifacts/s3-reference/complete.json')
        reference = {r['row']: r['raw'] for r in meta['rows']}
        check(len(reference) == len(rows), 'Qwen reference')
    print(model, 'loaded', round(monotonic()-t0, 2), flush=True)

    def score(pair):
        row, q = pair
        idx = row['dataset_row']
        source, tests = [file_max(snapshots[str(idx)], docs, matrix, q)
                         for snapshots, docs, matrix in stores]
        if reference:
            compare_reference(row, source, reference[idx])
        return dict(identity=identity(row), **policies(source, tests))

    results = []
    with ThreadPoolExecutor(workers) as pool:
        for i, result in enumerate(pool.map(score, zip(rows, queries, strict=True)), 1):
            results.append(result)
            if i % 100 == 0 or i == len(rows):
                print(model, i, '/', len(rows), round(monotonic()-t0, 2), flush=True)
    save(BASE/model/'rankings.json.gz', dict(model=model, rows=results, checksum=digest(results),
         reference_checks=len(reference), inputs={part: sha256_file(BASE/model/part/'complete.json')
                                                for part in ('queries', *PARTS)}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('--workers', type=int, default=5)
    p.add_argument('--verify-qwen', action='store_true')
    args = p.parse_args()
    rank(args.model, args.workers, args.verify_qwen)
