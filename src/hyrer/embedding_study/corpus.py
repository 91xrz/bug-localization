"""Recover the excluded paths from pre-fix snapshots. Freeze S3 text once for all models."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import multiprocessing
import os
from pathlib import PurePosixPath
from time import monotonic
import tokenize

from hyrer.config import ROOT, read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.retrieval.ast_chunking import ASTChunker
from hyrer.retrieval.candidates import test_role
from hyrer.retrieval.embeddings import digest
from hyrer.single.chunks import fingerprint, load_chunks, render
from hyrer.single.common import CFG, WORK, check, reports, save, sha
from hyrer.single.inventory import manifest, snapshot_root
from hyrer.single.vectors import queries

from . import BASE, PARTS

SETTINGS = CFG['retrieval']


def frozen_rows():
    rows = reports('test')
    for row, ref in zip(rows, SWEProtocol()._rows('test'), strict=True):
        check(all(row[k] == v for k, v in ref.items()), ref['dataset_row'])
        check(sha(json.dumps(row['gold'], sort_keys=True).encode()) == ref['labels_sha256'],
              ref['dataset_row'])
    return rows


def test_files(row):
    checksum, files = manifest(row)
    check(checksum == row['snapshot_sha256'], row['dataset_row'])
    tests = {}
    for path in row['excluded']:
        rel = PurePosixPath(path)
        check(test_role(path) and not rel.is_absolute() and '..' not in rel.parts, path)
        tests[path] = (sha((path+'\0'+files[path]).encode()), files[path])
    check(len(tests) == len(row['excluded']) and tests.keys().isdisjoint(row['files']), checksum)
    return tests


def partition_tests(rows):
    versions, snapshots = {}, {}
    with ThreadPoolExecutor(8) as pool:
        for row, tests in zip(rows, pool.map(test_files, rows), strict=True):
            snapshots[row['dataset_row']] = {p: k for p, (k, _) in tests.items()}
            for path, (key, checksum) in tests.items():
                if key not in versions:
                    versions[key] = (snapshot_root(row)/'source', path, checksum)
    return snapshots, versions


def decode_source(raw):
    # A small number of test fixtures exercise non-UTF-8 source encodings.
    try:
        return raw.decode('utf-8'), 'utf-8'
    except UnicodeDecodeError:
        encoding, _ = tokenize.detect_encoding(BytesIO(raw).readline)
        return raw.decode(encoding), encoding


def test_chunks(item):
    key, (root, path, checksum) = item
    source = root/path
    check(source.resolve(strict=True).is_relative_to(root.resolve()) and not source.is_symlink(), path)
    raw = source.read_bytes()
    check(sha(raw) == checksum and len(raw) <= SETTINGS['max_file_bytes'], source)
    text, encoding = decode_source(raw)
    chunks, _ = _chunker.chunks(path, text, SETTINGS['chunk_route'])
    check(chunks and ''.join(c['code'] for c in chunks) == text, path)
    check(all(c['token_count'] <= SETTINGS['max_tokens'] and
              c['prefix_tokens'] <= SETTINGS['prefix_max_tokens'] for c in chunks), path)
    return key, [c['index_text'] for c in chunks], encoding


def source_chunks(key):
    docs = load_chunks(key)
    check(docs and not test_role(docs[0]['file_path']), key)
    return key, [render(c, 'S3')['index_text'] for c in docs], 'utf-8'


def common_queries(rows):
    original = queries('test')
    instruction = 'Instruct: ' + SETTINGS['query_instruction'] + '\nQuery: '
    data = []
    for row in rows:
        q, _ = original[row['dataset_row']]
        body = q['embedding_text'].removeprefix(instruction)
        check(q['query_sha256'] == row['query_sha256'] and body.strip() and
              q['embedding_text'] == instruction + body and row['report'].startswith(body), q)
        data.append(dict(row=row['dataset_row'], body=body, truncated=q['truncated']))
    save(BASE/'queries.json.gz', data)


def build(part, workers):
    global _chunker
    started = monotonic()
    rows = frozen_rows()
    if part == 'source':
        check(read_json(WORK/'chunks/test.json')['fingerprint'] == fingerprint, 'S3 partitions')
        common_queries(rows)
        snapshots = {r['dataset_row']: r['files'] for r in rows}
        items = sorted({key for files in snapshots.values() for key in files.values()})
        process = source_chunks
    else:
        from transformers import AutoTokenizer
        os.environ['TOKENIZERS_PARALLELISM'] = 'false'
        snapshots, versions = partition_tests(rows)
        items = list(versions.items())
        process = test_chunks
        tokenizer = AutoTokenizer.from_pretrained(ROOT/SETTINGS['model_path'], local_files_only=True)
        tokenizer.model_max_length = 10**9
        _chunker = ASTChunker(tokenizer, SETTINGS)
    print(part, 'versions', len(items), flush=True)
    folder = BASE/part
    folder.mkdir(parents=True, exist_ok=True)
    catalog, ids, encodings = {}, {}, {}
    temp = folder/'texts.tmp'
    with multiprocessing.get_context('fork').Pool(workers) as pool, temp.open('wb') as stream:
        for i, (key, texts, encoding) in enumerate(pool.imap(process, items, chunksize=4), 1):
            if encoding != 'utf-8':
                encodings[key] = dict(path=versions[key][1], encoding=encoding)
            indices = []
            for text in texts:
                h = sha(text.encode())
                if h not in ids:
                    ids[h] = len(ids)
                    stream.write((json.dumps(text, ensure_ascii=False)+'\n').encode())
                indices.append(ids[h])
            catalog[key] = indices
            if i % 2000 == 0 or i == len(items):
                print(part, i, '/', len(items), 'distinct inputs', len(ids),
                      'seconds', round(monotonic()-started, 1), flush=True)
    temp.replace(folder/'texts.jsonl')
    save(folder/'catalog.json.gz', dict(snapshots=snapshots, catalog=catalog))
    save(folder/'complete.json', dict(partition=fingerprint, count=len(ids), keys=digest(list(ids)),
         texts=sha256_file(folder/'texts.jsonl'), catalog=sha256_file(folder/'catalog.json.gz'),
         encodings=encodings, file_versions=len(catalog), files=sum(map(len, snapshots.values())),
         chunks=sum(len(catalog[k]) for files in snapshots.values() for k in files.values())))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('part', choices=PARTS)
    p.add_argument('--workers', type=int, default=16)
    args = p.parse_args()
    build(args.part, args.workers)
