"""Rebuild UnionPlainClip and E5 evidence for four archived report-only generators."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from prepare_e5_views import OUT, REF, AB_PROTOCOL, evidence
from prepare_shared_lora import ROOT, checked, read, require, sha
from run_current_abc import BUNDLE, source_json, load_model
from rghr_rerank import seal, sealed
from score_e5_views import compute, existing, frozen, read_case
from bug_localization.b_generator_swap import validate_record
from bug_localization.frozen_abc import retrieval
from bug_localization.current_b import rank_current_b
from bug_localization.lightweight_hypothesis import definitions
from bug_localization.rghr import test_role
from bug_localization.swe_protocol import SWEProtocol
from e5_supplement import metrics, write_csv, summarize, paired
from analyze_e5_views import publish

ARMS = {'Mistral': '20261204_v1/mistral7b', 'Coder': '20261204_v1/qwen25coder7b',
        'Gemma': '20261205_additional_v1/gemma4_12b', 'Qwen2.5': '20261205_additional_v1/qwen25_7b'}
DEFAULT = 'Qwen3'
INPUTS = OUT / 'generator_inputs'


def replacement(folder, meta, raw, s0):
    key = f"{meta['position']:04d}.json"
    gen = folder / 'generation' / key
    generated = validate_record(gen, meta, raw['report'], read(folder / 'generation_identity.json'))
    path = folder / 'prepared' / key
    checksum = path.with_suffix('.sha256').read_text().strip()
    prev = checked(path, checksum)
    require(all(prev[k] == v for k, v in meta.items()) and prev['generation_sha256'] == sha(gen)
            and prev['status'] == generated['status'] and prev['a_result_sha256'] == s0['result_sha256']
            and prev['protocol_sha256'] == sha(folder/'downstream_protocol.json'), 'Misaligned generator output')
    if generated['status'] == 'failed':
        require(prev['error_type'] == 'GenerationError' and not prev['documents'], 'Unknown failure')
        return [], checksum
    require(prev['query'] == raw['query'] and raw['query'] and
            all(prev['source_hashes'].get(str((REF / s0['assets'] / f).relative_to(ROOT)))
                for f in ('chunks.json', 'candidates.json')), 'Inconsistent report or assets')
    # The sealed preparation contains the complete original Q0 ranking, before the old B0 policy.
    return prev['b_ranking'], checksum


def view(a, b, body, symbols):
    policy = rank_current_b(a, b, body, symbols)
    aid, bid = ({r['file_path']: r['top_chunk_ids'] for r in rank} for rank in (a, b))
    chunks = {p: list(dict.fromkeys(aid[p][:1] + bid[p]))[:3] for p in policy['AB']}
    return dict(B=policy['B'], prior=policy['prior'], chunks=chunks)


def prepare(job):
    meta, s0, retrieval_hash = job
    key = f"{meta['position']:04d}.json"
    path = INPUTS / key
    if path.exists():
        identity = sealed(path)['identity']
        require(identity['retrieval'] == retrieval_hash and identity['code'] == sha(Path(__file__)), 'Stale view')
        return key, sha(path)
    source = BUNDLE / 'retrieval' / (key+'.gz')
    require(sha(source) == retrieval_hash and all(meta[k] == s0[k] for k in meta), 'Mismatched A')
    raw = source_json(source)
    a = retrieval(raw['scores'], 0)
    ranks, checks = {}, {}
    for arm, run in ARMS.items():
        ranks[arm], checks[arm] = replacement(ROOT / 'results/b_generator_swap' / run, meta, raw, s0)
    symbols = raw.get('symbols', {})
    required = {p for b in ranks.values() for p in
                [r['file_path'] for r in b if not test_role(r['file_path'])][:50]}
    folder = REF / s0['assets']
    if required - symbols.keys():
        hashes = {r['file_path']: r['sha256'] for r in read(folder/'candidates.json')['files']}
        root = ROOT / 'repos' / meta['repository'] / meta['before_fix_sha'] / 'source'
        for p in sorted(required - symbols.keys()):
            require(sha(root/p) == hashes[p], 'Changed pre-fix file')
            symbols[p] = sorted(definitions((root/p).read_bytes().decode('utf-8', 'replace')))
    views = {n: view(a, b, raw['report'], symbols) if b else dict(B=[], prior={}, chunks={})
             for n, b in ranks.items()}
    wanted = {c for v in views.values() for ids in v['chunks'].values() for c in ids}
    docs = {d['chunk_id']: d for d in raw['documents'] if d['chunk_id'] in wanted}
    if wanted - docs.keys():
        docs.update(evidence(folder, wanted - docs.keys()))
    identity = dict(retrieval=retrieval_hash, code=sha(Path(__file__)), sources=checks)
    seal(path, dict(identity=identity, views=views, documents=docs, failed=[n for n, b in ranks.items() if not b]))
    return key, sha(path)


def jobs(manifest):
    sample = checked(REF / 'S0/samples.json', read(AB_PROTOCOL)['source_samples_sha256']['S0'])
    for meta in SWEProtocol().reports('test'):
        i = meta['position']
        full = sample[i-1]
        yield dict(meta, labels_sha256=full['labels_sha256']), full, manifest[f'retrieval/{i:04d}.json.gz']


def run(args):
    manifest, rows, summary = frozen('test')
    start = time.monotonic()
    if args.prepare:
        records = {}
        with ProcessPoolExecutor(args.workers) as pool:
            for i, (k, value) in enumerate(pool.map(prepare, jobs(manifest)), 1):
                records[k] = value
                if i % 50 == 0:
                    print('prepared', i, round(time.monotonic()-start, 1), flush=True)
        seal(OUT / 'generator_inputs.json', dict(files=records))
        return
    files = sealed(OUT / 'generator_inputs.json')['files']
    model = None
    if not args.analyze:
        require(0 <= args.shard < args.shards, 'Invalid shard')
        rows = rows[args.shard::args.shards]
        model = load_model('cuda:0')
    values, failures, costs, cases = defaultdict(list), defaultdict(list), Counter(), {}
    for i, row in enumerate(rows, 1):
        key = f"{row['position']:04d}.json"
        inp, ref = read_case(manifest, summary, row)
        data = sealed(INPUTS / key)
        require(sha(INPUTS / key) == files[key] and data['identity']['retrieval'] == manifest[f'retrieval/{key}.gz']
                and set(data['views']) == set(ARMS), 'Mismatched B input')
        path = OUT / 'generators' / key
        identity = dict(views=files[key], frozen=summary['checksums'][str(row['position'])],
                        engine=sha(Path(__file__).with_name('score_e5_views.py')))
        saved = sealed(path) if path.exists() else None
        require((saved is not None and saved['identity'] == identity) or (not args.analyze and saved is None),
                'Wrong or absent scores')
        result = compute(model, inp['query'], data['documents'], data['views'], existing(inp, ref), saved)
        if not saved:
            seal(path, dict(identity=identity, **result))
        cases[key] = sha(path)
        if args.analyze:
            for stage, cost in result['cost'].items():
                costs[stage] += cost['rows']
            for n in (DEFAULT, *ARMS):
                if n == DEFAULT:
                    failed = row['status'] == 'failed'
                    b, ab, abc = inp['B'], inp['paths'], ref['ranking']
                else:
                    failed = n in data['failed']
                    arm = data['views'][n]
                    b, ab, abc = arm['B'], list(arm['chunks']), result['ranks'][n]['ranking']
                for suffix, order in (('_B', b), ('_AB', ab), ('', abc)):
                    values[n+suffix].append(metrics(row, order, 'failed' if failed else 'ok'))
                    failures[n+suffix].append(failed)
        if i == 1 or i % 25 == 0 or i == len(rows):
            print('generators', i, '/', len(rows), round(time.monotonic()-start, 1), flush=True)
    if args.analyze:
        values = {k: np.asarray(v) for k, v in values.items()}
        pairs = [(n, DEFAULT) for n in ARMS]
        publish(args.analyze, 'generators', rows, values, failures, pairs, dict(scores=costs, cases=cases))
        mask = ~np.any([failures[n] for n in (DEFAULT, *ARMS)], axis=0)
        common = {n: v[mask] for n, v in values.items()}
        write_csv(args.analyze / 'generators-common.csv', list(summarize(
            common, {n: [np.zeros(mask.sum(), dtype=bool)] for n in values})))
        repos = [row['repository'] for row, ok in zip(rows, mask, strict=True) if ok]
        write_csv(args.analyze / 'generators-common-paired.csv', paired(common, pairs, repos))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare', action='store_true')
    group.add_argument('--shard', type=int)
    group.add_argument('--analyze', type=Path)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--shards', type=int, default=2)
    run(p.parse_args())
