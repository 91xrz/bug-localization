"""Full per-arm inference in the registered physical batches. No cross-arm logit reuse."""
import argparse
import math
from pathlib import Path
import time

from prepare_e5_views import OUT, ROUTES, BLOCKS
from prepare_shared_lora import require, sha
from run_current_abc import registration, load_model, validate_c
from score_e5_views import frozen, read_case, rerank
from score_shared_lora import score
from evaluate_shared_lora import forward, replay
from e5_generators import ARMS
import e5_capacity
from rghr_rerank import seal, sealed
from bug_localization.evidence_packets import file_packets

NATIVE = OUT.parent / 'v2'
STAGES = {'routes': ROUTES, 'blocks': BLOCKS, 'depth': ('K20','K50'),
          'capacity': ('8B',), 'generators': tuple(ARMS)}


def build(stage, row, inp, key, files):
    if stage in ('depth', 'capacity'):
        clean = {k: inp[k] for k in ('status', 'query', 'paths', 'prior', 'documents')}
        return {name: clean for name in STAGES[stage]}
    generator = stage == 'generators'
    src = OUT / ('generator_inputs' if generator else 'views') / key
    require(sha(src) == files[key], 'Changed evidence inventory')
    data = sealed(src)
    query = inp['query'] if generator else data['query']
    if not generator:
        require(data['identity']['frozen'] == row['input_sha256'] and
                (row['status'] == 'failed' or query == inp['query']), 'Wrong E5 query')
    arms = {}
    for name in STAGES[stage]:
        failed = name in data['failed'] if generator else row['status'] == 'failed' and not name.startswith('A')
        view = data['views'].get(name, dict(prior={}, chunks={}))
        chunks = view['chunks']
        docs = [data['documents'][cid] for ids in chunks.values() for cid in ids]
        paths = list(chunks)
        require((failed == (not paths)) and paths == list(dict.fromkeys(d['file_path'] for d in docs))
                and set(paths) == view['prior'].keys() and len(paths) <= 50 and
                all(1 <= len(ids) <= 3 for ids in chunks.values()), 'Wrong single-arm evidence')
        case = dict(query=query, status='failed' if failed else 'ok', paths=paths,
                    prior=view['prior'], documents=docs)
        if name != 'A+C':
            validate_c(case)
        arms[name] = case
    return arms


def joint(rr, inp, ref, depth):
    if inp['status'] == 'failed':
        return dict(u={}, ranking=[], cost={})
    head = ref['order'][:depth]
    packets = {p['file_path']: p['document'] for p in file_packets(inp['documents'])}
    scores, cost = score(rr, inp['query'], [packets[p] for p in head], 'kd', joint=True)
    u = dict(zip(head, scores, strict=True))
    return dict(u=u, ranking=rerank(ref['order'], ref['z'], u, inp['prior'], depth), cost=dict(joint=cost))


def verify(stage, name, case, ref, record):
    if stage == 'depth':
        k = int(name[1:])
        u = record['u']
        require(set(ref['order'][:k]) == u.keys() and all(map(math.isfinite, u.values()))
                and rerank(ref['order'], ref['z'], u, case['prior'], k) == record['ranking'], 'Wrong depth')
    else:
        replay(case, dict(identity=None, **record), None)
    cost = record['cost']
    if case['status'] == 'failed':
        require(not cost and not record['ranking'], 'Nonempty failed case')
    else:
        require(cost['joint']['rows'] == len(record['u']) and
                (stage == 'depth' or cost['max']['rows'] == len(case['documents'])), 'Incomplete native scoring')


def cases(stage, shard=None, shards=2):
    manifest, rows, summary = frozen('test')
    files = {}
    if stage in ('routes', 'blocks', 'generators'):
        name = 'generator_inputs' if stage == 'generators' else 'views'
        files = sealed(OUT/(name+'.json'))['files']
    if stage == 'capacity':
        _, model, previous = e5_capacity.inventory()
    else:
        model = registration()['C']['adapter_sha256']
    rr = None
    if shard is not None:
        require(0 <= shard < shards, 'Bad shard')
        rows = rows[shard::shards]
        rr = e5_capacity.load(previous) if stage == 'capacity' else load_model('cuda:0')
    script = sha(Path(__file__))
    start = time.monotonic()
    for i, row in enumerate(rows, 1):
        key = f"{row['position']:04d}.json"
        inp, ref = read_case(manifest, summary, row)
        arms = build(stage, row, inp, key, files)
        identity = dict(stage=stage, model=model, script=script, views=files.get(key), input=row['input_sha256'],
                        frozen=summary['checksums'][str(row['position'])])
        path = NATIVE/stage/key
        if not path.is_file():
            require(rr is not None, f'Missing native scores for {key}')
            predictions = {}
            for name, case in arms.items():
                if stage == 'depth':
                    out = joint(rr, case, ref, int(name[1:]))
                else:
                    # E3 and E4 identify the existing student/teacher forward paths. Weights are loaded above.
                    out = forward(rr, case, 'E4' if stage == 'capacity' else 'E3')
                verify(stage, name, case, ref, out)
                predictions[name] = out
            seal(path, dict(identity=identity, predictions=predictions))
        record = sealed(path)
        require(record['identity'] == identity and list(record['predictions']) == list(arms), 'Changed native run')
        for name, case in arms.items():
            verify(stage, name, case, ref, record['predictions'][name])
        if i == 1 or i % 25 == 0 or i == len(rows):
            print(stage, shard, i, '/', len(rows), round(time.monotonic()-start, 1), flush=True)
        yield row, inp, ref, arms, record['predictions'], sha(path)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage', choices=STAGES)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, default=2)
    args = p.parse_args()
    for _ in cases(args.stage, args.shard, args.shards):
        pass
