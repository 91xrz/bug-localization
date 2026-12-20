"""Measure matched reranking work across Qwen3 sizes, independent of ranking quality."""
from collections import defaultdict
import fcntl
import gc
from pathlib import Path
import random
import time

import torch

from run_e5_online import (BUNDLE, CFG, OUT, check_load, checked, digest, hardware, load_model, read,
                           registration, require, save, seal, sealed, sha, tick, verify)
from prepare_shared_lora import ROOT
from score_shared_lora import BASE_CONFIG, score
from run_shared_lora import checked_model
from evaluate_shared_lora import replay
from bug_localization.evidence_packets import file_packets
from bug_localization.sharded_reranking import ShardedLocalReranker

PLAN = CFG['capacity']
DEST = OUT / 'capacity'


def sample(rows, count, seed):
    """Largest-remainder project allocation, unseen ranks and labels."""
    groups = defaultdict(list)
    for row in rows:
        if row['status'] == 'ok':
            groups[row['repository']].append(row['position'])
    n = sum(map(len, groups.values()))
    require(0 < count <= n, 'Invalid capacity workload')
    quota = {p: count*len(g)//n for p, g in groups.items()}
    order = sorted(groups, key=lambda p: (-(count*len(groups[p]) % n), p))
    for p in order[:count-sum(quota.values())]:
        quota[p] += 1
    rng = random.Random(seed)
    positions = [i for p in sorted(groups) for i in rng.sample(groups[p], quota[p])]
    rng.shuffle(positions)
    require(len(set(positions)) == len(positions) == count, 'Invalid sample membership')
    return positions


def workload(row, manifest, summary):
    pos = row['position']
    name = f'inputs/{pos:04d}.json'
    require(manifest[name] == row['input_sha256'], 'Unverified frozen input')
    inp = checked(BUNDLE / name, row['input_sha256'])
    path = BUNDLE / f'predictions/test/cases/{pos:04d}.json'
    require(sha(path) == summary['checksums'][str(pos)], 'Changed reference head')
    rec = sealed(path)
    replay(inp, rec, dict(**summary['identity'], input=row['input_sha256'], reused_case=None))
    packets = {p['file_path']:p['document'] for p in file_packets(inp['documents'])}
    head = rec['order'][:10]
    require(inp['position'] == pos and len(head) == 10, 'Wrong frozen Joint workload')
    return dict(query=inp['query'], chunks=[d['embedding_text'] for d in inp['documents']],
                joint=[packets[p] for p in head])


def jobs(positions):
    for run in range(PLAN['passes']):
        direction = -1 if run % 2 else 1
        for name in PLAN['models'][::direction]:
            yield run+1, name, positions[::direction]


def model_for(name):
    if name == 'E5':
        return load_model('cuda:0')
    if name in ('0.6B', '4B'):
        return checked_model('base' if name == '0.6B' else 'teacher', 'cuda:0')
    from e5_capacity import inventory
    _, _, pinned = inventory()
    cfg = dict(read(BASE_CONFIG), model_path='models/Qwen3-Reranker-8B', device='cuda:0')
    rr = ShardedLocalReranker(ROOT, cfg)
    require(name == '8B' and rr.identity == pinned, 'Different 8B weights or runtime')
    return rr


def measure(rr, task):
    torch.cuda.reset_peak_memory_stats()
    start = tick()
    # All four use the score helper's 8/4 batch schedule on identical, sorted inputs.
    z, max_cost = score(rr, task['query'], task['chunks'], 'teacher')
    u, joint_cost = score(rr, task['query'], task['joint'], 'teacher', joint=True)
    elapsed = tick()-start
    return dict(max=max_cost, joint=joint_cost, wall_s=elapsed,
                peak_mib=torch.cuda.max_memory_allocated()/2**20, outputs=digest([z, u]))


def inputs():
    manifest = verify(registration())
    rows = checked(BUNDLE / 'data/test.json', manifest['data/test.json'])
    chosen = sample(rows, PLAN['sample_size'], CFG['seed'])
    by_pos = {r['position']: r for r in rows}
    warmup = [r['position'] for r in rows if r['status']=='ok' and r['position'] not in chosen][:PLAN['warmup']]
    summary = checked(BUNDLE / 'predictions/test/summary.json', manifest['predictions/test/summary.json'])
    tasks = {i: workload(by_pos[i], manifest, summary) for i in warmup+chosen}
    return chosen, warmup, tasks


def run():
    gpu = hardware()
    check_load()
    chosen, warmup, tasks = inputs()
    require(read(ROOT / 'configs/experiments/shared_lora_distillation_v1.json')['teacher_batch']
            == PLAN['batch_sizes'], 'Different batch size')
    protocol = DEST / 'protocol.json'
    ids = {str(p): digest(t) for p,t in tasks.items()}
    save(protocol, dict(plan=PLAN, seed=CFG['seed'], positions=chosen, warmup=warmup, workload=ids,
         hardware=gpu, manifest=sha(BUNDLE / 'manifest.json'), code=sha(Path(__file__)),
         timing=sha(Path(__file__).with_name('run_e5_online.py'))))
    check = sha(protocol)
    for trial, name, order in jobs(chosen):
        folder = DEST / f'pass{trial}' / name
        if (folder / 'complete.json').exists():
            require(read(folder / 'complete.json') == dict(protocol=check, n=len(order)), 'Stale pass')
            continue
        check_load()
        start = tick()
        rr = model_for(name)
        loaded = tick()
        save(folder / 'model.json', dict(name=name, identity=rr.identity,
             adapter=registration()['C']['adapter_sha256'] if name == 'E5' else None))
        warm = [measure(rr, tasks[pos])['wall_s'] for pos in warmup]
        session = folder / 'sessions' / f'{time.time_ns()}.json'
        seal(session, dict(protocol=check, load_s=loaded-start, warmups=warm))
        print(trial, name, 'ready', warm, flush=True)
        for j, pos in enumerate(order, 1):
            path = folder / f'{pos:04d}.json'
            identity = dict(protocol=check, position=pos, order=j, workload=ids[str(pos)],
                            model=sha(folder / 'model.json'), trial=trial)
            if path.exists():
                require(sealed(path)['identity'] == identity, 'Changed benchmark case')
                continue
            check_load()
            cost = measure(rr, tasks[pos])
            check_load()
            seal(path, dict(identity=identity, session=session.name, session_sha256=sha(session), **cost))
            if j == 1 or j%10 == 0 or j == len(order):
                print(trial, name, j, '/', len(order), round(tick()-start, 2), flush=True)
        save(folder / 'complete.json', dict(protocol=check, n=len(order)))
        del rr
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == '__main__':
    DEST.mkdir(parents=True, exist_ok=True)
    with (DEST / 'worker.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()
