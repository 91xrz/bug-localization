"""Build label-free UnionPlainClip inputs for one locked SWE split."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))

from bug_localization.current_b import load_current, rank_current_b
from bug_localization.lightweight_hypothesis import definitions
from bug_localization.rghr import test_role
from bug_localization.swe_protocol import SWEProtocol
from rghr_rerank import source_record, retrieve_documents, require, digest
from rghr_prepare import BUNDLE, REF, read, save, sha

CONFIG = ROOT / 'configs/experiments/shared_lora_distillation_v1.json'
CFG = read(CONFIG)
OUT = ROOT / CFG['output']
V3 = ROOT / 'results/rghr/v3'


def checked(path, expected):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == expected, f'Checksum mismatch: {path}')
    return json.loads(raw)


def split_rows(split):
    swe = SWEProtocol()
    if split == 'test':
        from run_shared_lora import verify_lock
        verify_lock()
    require(swe.config['id'] == CFG['splits'] and load_current()['id'] == CFG['candidate_policy'],
            'Wrong SWE or candidate protocol')
    definition = checked(ROOT / swe.config['source_definition'], swe.config['source_definition_sha256'])
    require(ROOT / definition['bundle'] == BUNDLE, 'Unexpected source bundle')
    manifest = checked(BUNDLE / 'manifest.json', definition['manifest_sha256'])['files']
    name = f'splits/{split}.json'
    entries = checked(BUNDLE / name, manifest[name]['sha256'])
    ranks = [None] * len(entries)
    if split != 'test':
        path = f'results/rghr/v3/evaluation/inventory_{split}.json'
        receipts = read(ROOT / 'docs/rghr/v3/receipts.json')['files']
        ranks = checked(ROOT / path, receipts[path])['rankings']
    samples = swe.selection_manifest(split)['samples']
    for meta, entry, sample, ref in zip(swe.reports(split), entries, samples, ranks, strict=True):
        require(all(entry[k] == meta[k] for k in meta if k != 'query_sha256')
                and entry['split'] == split and entry['input_sha256'] == manifest[entry['input_file']]['sha256']
                and hashlib.sha256(json.dumps(entry['gold'], sort_keys=True).encode()).hexdigest()
                == sample['labels_sha256'], 'SWE row or label mismatch')
        yield meta, entry, ref


def snapshot_symbols(folder, a, b):
    """Read definitions only for the eligible union, checking reconstructed pre-fix files."""
    keys = {r['file_path'] for r in a[:50] if not test_role(r['file_path'])}
    keys.update([r['file_path'] for r in b if not test_role(r['file_path'])][:50])
    hashes = {f['file_path']: f['sha256'] for f in read(folder / 'candidates.json')['files']}
    require(set(hashes) == {r['file_path'] for r in b}, 'Snapshot inventory changed')
    pieces = defaultdict(list)
    for c in read(folder / 'chunks.json'):
        if c['file_path'] in keys:
            pieces[c['file_path']].append(c['code'])
    result = {}
    for path in keys:
        raw = ''.join(pieces[path]).encode()
        if hashlib.sha256(raw).hexdigest() != hashes[path]:
            raw = b'\xef\xbb\xbf' + raw
        require(hashlib.sha256(raw).hexdigest() == hashes[path], f'Changed file {path}')
        result[path] = definitions(raw.decode())
    return result


def make_input(meta, entry, reference):
    key = f"{meta['position']:04d}"
    old = checked(BUNDLE / entry['input_file'], entry['input_sha256'])
    require(all(old[k] == v for k, v in meta.items()) and old['status'] == entry['status'],
            'Original query mismatch')
    if entry['status'] == 'failed':
        require(meta['position'] == 1274 and not old['documents'], 'Unexpected upstream failure')
        return dict(**meta, status='failed', query='', paths=[], prior={}, documents=[], B=[])
    raw_path = ROOT / 'results/b_lightweight/20261122_v1/inputs' / (key + '.json')
    records = {arm: source_record(arm, meta['position']) for arm in ('S0', 'H0')}
    require(records['S0']['assets'] == records['H0']['assets'], 'Inconsistent pre-fix snapshots')
    if reference:
        fn = V3 / 'inputs' / (key + '.gz')
        require(sha(fn) == fn.with_suffix('.sha256').read_text().strip(), 'Changed symbols')
        features = json.loads(gzip.decompress(fn.read_bytes()))
        raw = checked(raw_path, features['inputs']['source'])
        require(features['meta'] == meta and features['paths'] == [r['file_path'] for r in raw['b']],
                'Training or validation features misaligned')
        symbols = dict(zip(features['paths'], features['symbols'], strict=True))
        body = features['body']
    else:
        raw = read(raw_path)
        symbols = snapshot_symbols(REF / records['S0']['assets'], raw['a'], raw['b'])
        body = read(REF / 'generation' / (key + '.json'))['payload']['original_report']
    require(all(raw['sample'][k] == v for k, v in meta.items())
            and hashlib.sha256(json.dumps({'body': body}, sort_keys=True).encode()).hexdigest()
            == meta['query_sha256'], 'Report or snapshot mismatch')
    policy = rank_current_b(raw['a'], raw['b'], body, symbols)
    if reference:
        ref = checked(V3 / 'rankings/inventory/swe' / (key + '.json'), reference)
        require(ref['meta'] == meta and ref['methods']['UnionPlainClip'] == policy, 'B replay mismatch')
    paths = policy['AB']
    by_file = retrieve_documents(meta, paths, records)
    docs = [d for p in paths for d in by_file[p]]
    require(not any(test_role(p) for p in paths) and all(1 <= len(by_file[p]) <= 3 for p in paths)
            and len({d['chunk_id'] for d in docs}) == len(docs), 'Invalid A1/Q0 evidence')
    # Cross-check all shared files against the frozen production query and selection.
    for p in set(paths).intersection(old['new_order']):
        require({d['chunk_id']: d['embedding_text'] for d in by_file[p]} ==
                {d['chunk_id']: d['embedding_text'] for d in old['documents'] if d['file_path'] == p},
                f'Changed A1/Q0 chunks for {key} {p}')
    return dict(**meta, status='ok', query=old['query'], paths=paths, prior=policy['prior'],
                B=policy['B'], documents=docs, retrieval_sha256=sha(raw_path),
                source_sha256=[r['result_sha256'] for r in records.values()])


def prepare(item):
    meta, entry, reference = item
    path = OUT / 'inputs' / f"{meta['position']:04d}.json"
    fingerprint = digest([meta, entry['input_sha256'], reference, sha(Path(__file__)),
                          sha(CONFIG), sha(ROOT / 'configs/baselines/current_b.json')])
    receipt = path.with_suffix('.receipt.json')
    if receipt.exists():
        record = read(receipt)
        require(record['source'] == fingerprint, 'Preparation source changed')
        inp = checked(path, record['input_sha256'])
    else:
        inp = make_input(meta, entry, reference)
        save(path, inp)
        save(receipt, dict(source=fingerprint, input_sha256=sha(path)))
    require(all(inp[k] == v for k, v in meta.items()), 'Incorrect prepared case')
    return dict(**meta, status=inp['status'], id=entry['id'], gold=entry['gold'],
                input_file=str(path.relative_to(ROOT)), input_sha256=sha(path),
                files=len(inp['paths']), chunks=len(inp['documents']),
                positives=len(set(inp['paths']).intersection(entry['gold'])))


def build(split, workers):
    start = time.monotonic()
    rows = []
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(prepare, list(split_rows(split))):
            rows.append(row)
            if len(rows) % 25 == 0:
                print(split, len(rows), round(time.monotonic() - start, 1), flush=True)
    if split == 'train':
        require(sum(r['positives'] > 0 for r in rows) == CFG['train_reports'], 'Training cohort changed')
    save(OUT / 'data' / (split + '.json'), rows)
    print(split, len(rows), 'reports, no positive:', sum(not r['positives'] for r in rows),
          'chunks:', sum(r['chunks'] for r in rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('splits', nargs='+', choices=('train', 'validation', 'test'))
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    for name in args.splits:
        build(name, args.workers)
