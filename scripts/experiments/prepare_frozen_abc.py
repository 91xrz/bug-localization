"""Archive complete A/Q0 chunk similarities and verify them against E5's exact C inputs."""
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import time

from prepare_shared_lora import ROOT, REF, OUT, checked, read, require, sha, snapshot_symbols
from bug_localization.frozen_abc import prepare_abc
from bug_localization.swe_protocol import SWEProtocol

NAME = 'hyrer_abc_e5_v1'
BUNDLE = ROOT / 'results/frozen_baselines' / NAME
STUDY = ROOT / 'results/shared_lora_distillation/mixed_v1'
AB_PROTOCOL = ROOT / 'docs/ab-test/protocol.json'
GENERATOR = REF / 'generation/0002.json'
SELECTION = ROOT / 'docs/shared-lora-mixed/receipts.json'


def raw_record(record, meta):
    row = checked(REF / record['result_file'], record['result_sha256'])
    require(all(row[k] == record[k] == v for k, v in meta.items())
            and row['assets'] == record['assets'] and row['file_aggregation'] == 'max'
            and row['status'] == record['status'] == 'ok'
            and row['candidate_fingerprint'] == record['candidate_fingerprint'], 'Unpaired retrieval source')
    return row


def merge_scores(a, b):
    scores = {}
    remaining = {} if b is None else {(r['file_path'], r['chunk_id']): r['cosine_similarity']
                                       for r in b['chunk_scores']}
    require(b is None or len(remaining) == len(b['chunk_scores']), 'Duplicate Q0 scores')
    for r in a['chunk_scores']:
        p, cid = r['file_path'], r['chunk_id']
        values = [cid, r['cosine_similarity']]
        if b is not None:
            values.append(remaining.pop((p, cid)))
        scores.setdefault(p, []).append(values)
    require(not remaining, 'Additional Q0 chunks')
    return scores


def archive(job):
    meta, row, s0, h0, generator = job
    key = f"{meta['position']:04d}"
    path = BUNDLE / 'retrieval' / (key + '.json.gz')
    inp = checked(ROOT / row['input_file'], row['input_sha256'])
    require(all(row[k] == inp[k] == s0[k] == h0[k] == v for k, v in meta.items())
            and row['status'] == inp['status'] == h0['status'], f'Wrong row {key}')
    gen = read(REF / f'generation/{key}.json')
    body = gen['payload']['original_report']
    require(gen['identity'] == generator and all(gen['sample'][k] == v for k, v in meta.items())
            and hashlib.sha256(json.dumps({'body': body}, sort_keys=True).encode()).hexdigest()
            == meta['query_sha256'], f'Changed hypothesis input {key}')
    a = raw_record(s0, meta)
    source = dict(position=row['position'], status=row['status'], report=body,
                  hypothesis=gen.get('hypothesis'), query=inp['query'], documents=inp['documents'])
    if row['status'] == 'failed':
        require(key == '1274' and gen['generation_error'] and not gen['query'], 'Unverified failure')
        b = None
    else:
        b = raw_record(h0, meta)
        require(s0['assets'] == h0['assets'] and s0['candidate_fingerprint'] == h0['candidate_fingerprint']
                and inp['source_sha256'] == [s0['result_sha256'], h0['result_sha256']], 'Changed A/Q0 sources')
        require(gen['query'] == b['query'] == '\n'.join(gen['hypothesis'][k] for k in
                ('context', 'functionality', 'logic')), f'Q0 differs at {key}')
        require(a['query_info']['embedding_text'].split('\nQuery: ', 1)[-1] == inp['query'],
                f'Visible query differs at {key}')
        symbols = snapshot_symbols(REF / s0['assets'], a['ranking'], b['ranking'])
        source['symbols'] = {p: sorted(symbols[p]) for p in sorted(symbols)}
    source['scores'] = merge_scores(a, b)
    prepared = prepare_abc(source)
    require(prepared['A'] == [r['file_path'] for r in a['ranking'][:50]]
            and all(prepared[k] == inp[k] for k in ('query', 'documents', 'paths', 'B', 'prior')),
            f'Inconsistent ABC evidence at {key}')
    raw = json.dumps(source, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    if path.exists():
        require(gzip.decompress(path.read_bytes()) == raw, f'Changed archived retrieval {key}')
    else:
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(raw, compresslevel=1, mtime=0))
        tmp.replace(path)
    return key, sha(path)


def jobs():
    protocol = read(AB_PROTOCOL)
    scores = {role: checked(REF / role / 'samples.json', protocol['source_samples_sha256'][role])
              for role in ('S0', 'H0')}
    generator = read(GENERATOR)['identity']
    swe = SWEProtocol()
    receipts = read(SELECTION)
    test_lock = STUDY / 'test_inputs_locked.json'
    test = checked(test_lock, receipts['sources'][str(test_lock.relative_to(ROOT))])
    exp = checked(OUT / 'protocol.json', read(STUDY / 'protocol.json')['config']['source_protocol_sha256'])
    for split, checksum in [('validation', exp['sha256'][str((OUT / 'data/validation.json').relative_to(ROOT))]),
                            ('test', test['inputs'])]:
        rows = checked(OUT / f'data/{split}.json', checksum)
        for meta, row in zip(swe.reports(split), rows, strict=True):
            i = meta['position']-1
            yield meta, row, scores['S0'][i], scores['H0'][i], generator


def prepare(workers):
    (BUNDLE / 'retrieval').mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with ProcessPoolExecutor(workers) as pool:
        hashes = {}
        for i, (key, checksum) in enumerate(pool.map(archive, jobs()), 1):
            hashes[key] = checksum
            if i % 50 == 0 or i == 1694:
                print('retrieval', i, round(time.monotonic()-start, 1), flush=True)
    require(len(hashes) == 1694, 'Wrong development and test inventory')
    return hashes
