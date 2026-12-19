"""Build single-route and fixed-pool chunk controls from pre-fix scores and AST64 chunks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import mmap
from pathlib import Path
import re
import time

from prepare_shared_lora import ROOT, REF, checked, read, require, sha
from prepare_frozen_abc import AB_PROTOCOL
from run_current_abc import BUNDLE, registration, source_json, verify
from rghr_rerank import seal, sealed
from bug_localization.frozen_abc import retrieval
from bug_localization.lightweight_hypothesis import normalize
from bug_localization.nof_reference import rank_nof
from bug_localization.swe_protocol import SWEProtocol

OUT = ROOT / 'results/e5_supplement/v1'
ROUTES = ('A+C', 'B+C', 'A_filtered+C')
BLOCKS = ('C1', 'C2')
FIELDS = ('chunk_id', 'file_path', 'embedding_text', 'start_line', 'end_line')


def evidence(folder, wanted):
    """Read just the requested chunks, recomputing the content-addressed IDs."""
    found = {}
    with (folder / 'chunks.json').open('rb') as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        for match in re.finditer(rb'\n    "chunk_id": "([a-f0-9]{64})"', mm):
            cid = match[1].decode()
            if cid not in wanted:
                continue
            start = mm.rfind(b'\n  {', 0, match.start())
            end = mm.find(b'\n  }', match.end())
            require(0 <= start < end, 'Malformed chunk')
            row = json.loads(mm[start+3:end+4])
            payload = [row[k] for k in ('route', 'file_path', 'parent_id', 'start_byte', 'end_byte', 'embedding_text')]
            require(row['route'] == 'blagent_ast' and cid == row['chunk_id'] and cid not in found
                    and cid == hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest(),
                    'Changed AST64 evidence')
            found[cid] = {k: row[k] for k in FIELDS}
    require(found.keys() == wanted, 'Missing evidence')
    return found


def filtered(a, b, source):
    # Reading the registered policy's own b_score also handles its all-zero fallback.
    return rank_nof(a, b, dict.fromkeys([r['file_path'] for r in b], 0.), (),
                    source['report'], source['symbols'], scope='UnionClip', explain=True)


def single(paths, scores, ids):
    return dict(prior={p: scores[p] for p in paths}, chunks={p: ids[p] for p in paths})


def build(meta, raw, inp, s0):
    a = retrieval(raw['scores'], 0)
    ids = {r['file_path']: r['top_chunk_ids'] for r in a}
    paths = list(ids)[:50]
    query = inp['query']
    views = {'A+C': single(paths, normalize(a), ids)}
    # A_filtered is a matched control. Its ranking/score does not use structural evidence.
    shadow = filtered(a, a, dict(report='', symbols=dict.fromkeys(ids, ())))
    views['A_filtered+C'] = single(shadow['B'], {p: v['b_score'] for p, v in shadow['evidence'].items()}, ids)
    if raw['status'] == 'ok':
        b = retrieval(raw['scores'], 1)
        policy = filtered(a, b, raw)
        require((policy['AB'], policy['prior'], policy['B']) == (inp['paths'], inp['prior'], inp['B']),
                'Incorrect AB pool or priors')
        bid = {r['file_path']: r['top_chunk_ids'] for r in b}
        views['B+C'] = single(policy['B'], {p: v['b_score'] for p, v in policy['evidence'].items()}, bid)
        views['C1'] = single(inp['paths'], inp['prior'], ids)
        views['C2'] = single(inp['paths'], inp['prior'], bid)
        c3 = [cid for p in inp['paths'] for cid in list(dict.fromkeys(ids[p][:1] + bid[p]))[:3]]
        require(c3 == [d['chunk_id'] for d in inp['documents']], 'Different C3 evidence')
    else:
        require(meta['position'] == 1274, 'Unexpected failure')
        s = checked(REF / s0['result_file'], s0['result_sha256'])
        query = s['query_info']['embedding_text'].split('\nQuery: ', 1)[1]
        require(paths == [r['file_path'] for r in s['ranking'][:50]], 'Failed to recover independent A')
    wanted = {cid for v in views.values() for cids in v['chunks'].values() for cid in cids}
    docs = evidence(REF / s0['assets'], wanted)
    require(query.strip() and all(docs[d['chunk_id']] == d for d in inp['documents']), 'Wrong snapshot')
    return dict(meta=meta, query=query, views=views, documents=docs)


def prepare(job):
    meta, s0, source_hash, input_hash, dest = job
    key = f"{meta['position']:04d}.json"
    path = dest / key
    identity = dict(retrieval=source_hash, frozen=input_hash, source=s0['result_sha256'], assets=s0['assets'],
                    code=sha(Path(__file__)))
    if path.exists():
        require(sealed(path)['identity'] == identity, 'Conflicting preparation')
    else:
        source = BUNDLE / 'retrieval' / (key + '.gz')
        require(sha(source) == source_hash and all(s0[k] == v for k, v in meta.items()), 'Wrong retrieval')
        inp = checked(BUNDLE / 'inputs' / key, input_hash)
        raw = source_json(source)
        require(raw['position'] == meta['position'] and raw['status'] == inp['status']
                and all(inp[k] == v for k, v in meta.items()), 'Mismatched frozen input')
        seal(path, dict(identity=identity, **build(meta, raw, inp, s0)))
    return key, sha(path)


def jobs(dest):
    manifest = verify(registration())
    s0 = checked(REF / 'S0/samples.json', read(AB_PROTOCOL)['source_samples_sha256']['S0'])
    for meta in SWEProtocol().reports('test'):
        key = f"{meta['position']:04d}.json"
        yield (meta, s0[meta['position']-1], manifest[f'retrieval/{key}.gz'], manifest[f'inputs/{key}'], dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    start = time.monotonic()
    with ProcessPoolExecutor(args.workers) as pool:
        files = {}
        for i, (key, checksum) in enumerate(pool.map(prepare, jobs(OUT / 'views')), 1):
            files[key] = checksum
            if i % 50 == 0 or i == 1294:
                print('prepared', i, round(time.monotonic()-start, 2), flush=True)
    seal(OUT / 'views.json', dict(files=files))
