"""Numerical audit. Independently batch two reports per SWE project without cross-arm score reuse."""
import argparse
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import time

import e5_capacity
from prepare_e5_views import OUT
from prepare_shared_lora import require, sha, read
from rghr_rerank import seal, sealed, digest
from run_current_abc import load_model, registration
from score_e5_views import existing, rerank, read_case, frozen
from evaluate_shared_lora import forward, replay
from score_shared_lora import score
from bug_localization.evidence_packets import file_packets
from bug_localization.shared_lora import exact_ap
from e5_supplement import write_csv, SEED

AUDIT = OUT / 'batch_check'


def select(rows):
    by_project = defaultdict(list)
    for r in rows:
        by_project[r['repository']].append(r)
    def key(r):
        return sha256(f"{SEED}:{r['position']}".encode()).digest()
    return [r for p in sorted(by_project) for r in sorted(by_project[p], key=key)[:2]]


def supplemental(stage, key, cache):
    path = OUT / stage / key
    checks = read(OUT / 'analysis' / stage / (stage + '-audit.json'))['cases']
    require(sha(path) == checks[key], 'Prediction outside published audit')
    record = sealed(path)
    for role in cache:
        require(cache[role].keys().isdisjoint(record['scores'][role]), 'Overlapping supplemental logit')
        cache[role].update(record['scores'][role])
    return record


def inputs(model, row, inp, ref, old):
    key = f"{row['position']:04d}.json"
    if model == '8B':
        cache = e5_capacity.imported(row, inp, key, *old)
        stored = supplemental('capacity', key, cache)
        yield '8B', inp, cache, stored['ranks']['8B']
        return
    base = existing(inp, ref)
    yield 'C3', inp, base, ref
    for stage, dest in [('routes', 'views'), ('blocks', 'views'), ('generators', 'generator_inputs')]:
        if stage == 'generators':
            base = existing(inp, ref)
        saved = supplemental(stage, key, base)
        path = OUT / dest / key
        require(sha(path) == saved['identity']['views'], 'Changed evidence')
        source = sealed(path)
        for name, result in saved['ranks'].items():
            view = source['views'][name]
            docs = [source['documents'][c] for ids in view['chunks'].values() for c in ids]
            case = dict(query=inp['query'], status='ok' if docs else 'failed', paths=list(view['chunks']),
                        prior=view['prior'], documents=docs)
            yield name, case, base, result
    cache = existing(inp, ref)
    depth = supplemental('depth', key, cache)['ranks']['C3']
    for k in (20, 50):
        yield 'K' + str(k), inp, cache, dict(order=depth['order'], z=depth['z'], ranking=depth[f'K{k}'])


def compare(row, name, inp, expected, cache, actual, k):
    docs = inp['documents']
    chunks = [cache['max'][d['chunk_id']] for d in docs]
    packets = {p['file_path']: digest(p['document']) for p in file_packets(docs)}
    u = {p: cache['joint'][packets[p]] for p in expected['order'][:k]}
    order, ranking = expected['order'], expected['ranking']
    require(rerank(order, expected['z'], u, inp['prior'], k) == ranking, 'Different reference order')
    if name == 'C3':
        require(chunks == actual['chunks'] and u == actual['u'] and actual['ranking'] == ranking,
                'Fresh frozen E5 differs')
    a, b = ranking[:10], actual['ranking'][:10]
    joint = u.keys() & actual['u'].keys()
    return dict(repository=row['repository'], position=row['position'], arm=name, status=inp['status'],
                chunks=len(docs), changed_chunks=sum(a != b for a, b in zip(chunks, actual['chunks'], strict=True)),
                common_joint=len(joint), changed_joint=sum(u[p] != actual['u'][p] for p in joint),
                changed_max_order=int(order != actual['order']), changed_top10_order=int(a != b),
                changed_top10_set=int(set(a) != set(b)), changed_first=int(a[:1] != b[:1]),
                cached_ap=float(exact_ap(a, row['gold'])), fresh_ap=float(exact_ap(b, row['gold'])))


def run(model, output):
    manifest, rows, summary = frozen('test')
    selected = select(rows)
    require(len(selected) == 24 and all(r['status'] == 'ok' for r in selected), 'Wrong audit sample')
    if model == 'E5':
        old, identifier = None, registration()['C']['adapter_sha256']
        rr = None if output else load_model('cuda:0')
    else:
        index, identifier, previous = e5_capacity.inventory()
        old = (index, identifier)
        rr = None if output else e5_capacity.load(previous)
    results, start = [], time.monotonic()
    for i, row in enumerate(selected, 1):
        inp, ref = read_case(manifest, summary, row)
        for name, case, cache, expected in inputs(model, row, inp, ref, old):
            k = {'K20': 20, 'K50': 50}.get(name, 10)
            identity = dict(model=identifier, script=sha(Path(__file__)), arm=name, input=digest(case))
            path = AUDIT / name / f"{row['position']:04d}.json"
            if not path.exists():
                require(rr is not None, 'Incomplete batch audit')
                if k == 10:
                    rec = forward(rr, case, 'E3' if model == 'E5' else 'E4')
                else:
                    # The Max pass is identical for all three depths. Only Joint is batched anew.
                    head = ref['order'][:k]
                    packets = {p['file_path']: p['document'] for p in file_packets(case['documents'])}
                    fresh, _ = score(rr, case['query'], [packets[p] for p in head], 'kd', joint=True)
                    u = dict(zip(head, fresh, strict=True))
                    rec = dict(order=ref['order'], chunks=ref['chunks'], u=u,
                               ranking=rerank(ref['order'], ref['z'], u, case['prior'], k))
                seal(path, dict(identity=identity, **rec))
            rec = sealed(path)
            if k == 10:
                replay(case, rec, identity)
            else:
                require(rec['identity'] == identity and rec['order'] == ref['order']
                        and rec['chunks'] == ref['chunks'] and rec['u'].keys() == set(ref['order'][:k])
                        and rec['ranking'] == rerank(ref['order'], ref['z'], rec['u'], case['prior'], k),
                        'Different full-batch depth')
            results.append(compare(row, name, case, expected, cache, rec, k))
        print(model, i, '/', len(selected), round(time.monotonic()-start, 1), flush=True)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group(required=True)
    options.add_argument('--score', choices=['E5', '8B'])
    options.add_argument('--analyze', type=Path)
    args = parser.parse_args()
    if args.analyze:
        write_csv(args.analyze, run('E5', args.analyze) + run('8B', args.analyze))
    else:
        run(args.score, None)
