"""Lock all paired development comparisons before opening official test inputs or predictions."""
import argparse
import fcntl
import math
from pathlib import Path
from statistics import mean
import sys

from train_shared_mixed import (ARMS, CFG, LOCK, OUT, PROTOCOL, ROOT, SEEDS, base, checked, folder, identity,
                                read, require, reused, save, sha, spec, verify)
from bug_localization.mixed_supervision import best_setting
from evaluate_shared_lora import case_path, predict, summarize
from rghr_rerank import seal, sealed
sys.path.insert(0, str(ROOT / 'scripts/analysis'))
from analyze_shared_mixed import report, table

DEV = OUT / 'analysis/validation'
GRID = DEV / 'grid.json'
PLANNED = ('grid.json', 'selection.csv', 'matched.csv', 'cases.csv', 'comparison.json', 'scores.csv', 'paired.csv')


def pins():
    files = (Path(__file__).resolve(), ROOT / 'scripts/analysis/analyze_shared_mixed.py',
             ROOT / 'scripts/experiments/control_shared_mixed.py',
             ROOT / 'configs/baselines/shared_lora_distillation_v1.json')
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def verify_trial(trial):
    path = folder(trial)
    meta = read(path / 'protocol.json')
    old = reused(trial)
    protocol = CFG['source_protocol_sha256'] if old else sha(PROTOCOL)
    require(read(path / 'complete.json') == dict(steps=444, protocol=protocol), 'Trial incomplete')
    seed, lr = trial['seed'], trial['lr']
    ref = base.trial_dir('kd', seed, base.CFG['learning_rates'][0])
    match = read(ref / 'protocol.json')
    expected = (dict(role=ARMS[trial['arm']]['objective'], seed=seed, learning_rate=lr)
                if old else trial)
    require(meta == dict(**expected, initial=match['initial'], trainable=match['trainable'],
                         pairs=sha(base.OUT / 'data/pairs.json'), protocol=protocol), 'Unpaired trial')
    for epoch in range(1, CFG['epochs']+1):
        name = f'order{epoch}.json'
        require(sha(path / name) == sha(ref / name), 'Paired training order changed')
        if not old:
            losses = read(path / f'train{epoch}.json')
            require(len(losses) == 592 and list(losses) == read(path / name), 'Loss coverage changed')
            for total, label, kd in losses.values():
                require(all(math.isfinite(v) and v >= 0 for v in (total, label, kd))
                        and math.isclose(total, label + trial['eta']*kd, rel_tol=1e-6, abs_tol=1e-8)
                        and (trial['arm'] != 'E1' or kd == 0), 'Incorrect training objective')
    return path


def check_adapter(trial, epoch):
    dest = folder(trial)
    path = dest / f'epoch{epoch}'
    meta = read(path / 'adapter_config.json')
    adapter = sha(path / 'adapter.safetensors')
    require(meta['adapter_sha256'] == adapter and meta['protocol_sha256'] == sha(dest / 'protocol.json')
            and all(meta[k] == base.CFG[k] for k in ('rank', 'alpha')), 'Training lineage mismatch')
    return dict(adapter=adapter, config=sha(path / 'adapter_config.json'), summary=sha(path / 'summary.json'))


def development(arm, index, rows):
    """Replay 2 seeds x 3 epochs, including the unselected checkpoints."""
    grid = []
    for epoch in range(1, CFG['epochs']+1):
        records = []
        for seed in SEEDS:
            trial = spec(arm, seed, index)
            dest = verify_trial(trial)
            hashes = check_adapter(trial, epoch)
            path = dest / f'epoch{epoch}'
            summary = summarize(path, rows, identity(trial, hashes['adapter']), 'validation')
            require(summary['reports'] == len(summary['checksums']) == 400, 'Incomplete development coverage')
            records.append(dict(seed=seed, **hashes, **{k: summary[k] for k in ('metrics', 'ap_sum', 'top1_hits')}))
        grid.append(dict(index=index, lr=trial['lr'], eta=trial['eta'], epoch=epoch, per_seed=records))
    return grid


def choose(grid):
    require(set(grid) == set(ARMS), 'Wrong method inventory')
    for arm, settings in grid.items():
        expected = [(i, lr, eta, e) for i, (lr, eta) in enumerate(ARMS[arm]['grid'])
                    for e in range(1, CFG['epochs']+1)]
        require([(r['index'], r['lr'], r['eta'], r['epoch']) for r in settings] == expected,
                'Unequal selection budget')
    return {a: best_setting(grid[a], SEEDS) for a in ARMS}


def grid_tables(grid, winners):
    trials = []
    for arm, settings in grid.items():
        for row in settings:
            for record in row['per_seed']:
                trials.append(dict(arm=arm, seed=record['seed'], lr=row['lr'], eta=row['eta'],
                                   epoch=row['epoch'], selected=int(row == winners[arm]),
                                   ap_sum=record['ap_sum'], top1_hits=record['top1_hits'],
                                   **record['metrics'], adapter=record['adapter']))
    table(DEV / 'selection.csv', trials)
    matched = []
    for joint, filtered in zip(grid['E5'], grid['E6'], strict=True):
        params = {k: joint[k] for k in ('lr', 'eta', 'epoch')}
        require(all(filtered[k] == v for k, v in params.items()), 'Unmatched filter comparison')
        pairs = [(a['metrics']['MAP@10'], b['metrics']['MAP@10'])
                 for a, b in zip(joint['per_seed'], filtered['per_seed'], strict=True)]
        for seed, (a, b) in zip([*SEEDS, 'mean'], [*pairs, tuple(map(mean, zip(*pairs)))], strict=True):
            matched.append(dict(**params, seed=seed, E5=a, E6=b, delta=b-a))
    table(DEV / 'matched.csv', matched)


def selected_run(winners, arm, seed):
    row = winners[arm]
    trial = spec(arm, seed, row['index'])
    hashes = check_adapter(trial, row['epoch'])
    selected = row['per_seed'][SEEDS.index(seed)]
    require(selected['seed'] == seed and all(selected[k] == v for k, v in hashes.items()),
            'Selected adapter or development evidence changed')
    return folder(trial) / f"epoch{row['epoch']}", identity(trial, selected['adapter'])


def select():
    verify()
    base.check_inputs('validation')
    rows = read(base.OUT / 'data/validation.json')
    grid = {arm: [r for index in range(2) for r in development(arm, index, rows)] for arm in ARMS}
    winners = choose(grid)
    save(GRID, grid)
    grid_tables(grid, winners)
    runs = {(a, s): selected_run(winners, a, s) for a in ARMS for s in SEEDS}
    result = report('validation', rows, runs)
    require(result['predictions'] == 3200, 'Incomplete development comparison')
    record = dict(protocol=sha(PROTOCOL), code=pins(), checkpoints=48, reports=400,
                  validation={name: sha(DEV / name) for name in PLANNED}, selected=winners)
    seal(LOCK, record)
    verify_lock()
    print('Locked development choices', sha(LOCK), flush=True)


def verify_lock():
    require(LOCK.is_file(), 'Finish the 400-report comparison and freeze all arms first')
    verify()
    lock = sealed(LOCK)
    require(lock['protocol'] == sha(PROTOCOL) and lock['code'] == pins()
            and (lock['checkpoints'], lock['reports']) == (48, 400)
            and lock['validation'] == {name: sha(DEV / name) for name in PLANNED}
            and lock['selected'] == choose(read(GRID)), 'Development lock changed')
    for arm in ARMS:
        for seed in SEEDS:
            selected_run(lock['selected'], arm, seed)
    return lock['selected']


def test_inputs():
    """The only path to the official data. Verify the new selection before the historical one."""
    winners = verify_lock()
    historical = base.verify_lock()
    registry = read(ROOT / 'configs/baselines/shared_lora_distillation_v1.json')
    manifest = checked(ROOT / registry['bundle'] / 'manifest.json', registry['manifest_sha256'])
    receipt = checked(base.OUT / 'test_inputs_locked.json', manifest['test_inputs_locked.json'])
    require(receipt['lock'] == sha(base.LOCK) == registry['selection_sha256']
            and receipt['inputs'] == manifest['data/test.json'], 'Different input inventory')
    rows = checked(base.OUT / 'data/test.json', receipt['inputs'])
    require(len(rows) == 1294 and [r['position'] for r in rows if r['status'] == 'failed'] == [1274],
            'Incomplete test cohort')
    runs = {}
    for arm in ARMS:
        for seed in SEEDS:
            model, dev_id = selected_run(winners, arm, seed)
            adapter = dev_id['max']
            if (arm in ('E1', 'E3') and seed == historical['seed']
                    and adapter == base.test_identity(arm, historical)['max']):
                # Reuse only an identical, already frozen control. Check every raw case at replay.
                path = base.OUT / 'test' / arm
                require(sha(path / 'summary.json') == manifest[f'test/{arm}/summary.json'],
                        'Unverified historical control')
                runs[arm, seed] = (path, base.test_identity(arm, historical), None)
            else:
                test_id = dict(arm=dev_id['arm'], method=arm, seed=seed, max=adapter, joint=adapter,
                               protocol=sha(PROTOCOL), split='test', lock=sha(LOCK))
                runs[arm, seed] = (OUT / 'test' / arm / f'seed{seed}', test_id, model)
    save(OUT / 'test_inputs_locked.json', dict(lock=sha(LOCK), inputs=receipt['inputs'],
         sources={f'{a}_{s}': dict(path=str(path.relative_to(ROOT)), identity=ident, reused=model is None)
                  for (a, s), (path, ident, model) in runs.items()}))
    return rows, runs


def test(arm, seed, device, shard=None):
    rows, runs = test_inputs()
    path, ident, model = runs[arm, seed]
    if model is None:
        print('Replaying identical frozen control', arm, seed, flush=True)
        summarize(path, rows, ident, 'test')
        return
    path.mkdir(parents=True, exist_ok=True)
    with (path / f'worker_{shard}.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rr = None
        subset = rows if shard is None else rows[shard::4]
        if not (path / 'summary.json').exists() and any(not case_path(path, row).is_file() for row in subset):
            rr = base.checked_model('label' if arm == 'E1' else 'kd', device)
            base.load_adapter(rr, model)
        if shard is not None:
            for _ in predict(path, rows, ident, rr, shard=shard, shards=4):
                pass
            return
        summary = summarize(path, rows, ident, 'test', rr)
        print(arm, seed, summary['metrics'], flush=True)


def audit():
    rows, runs = test_inputs()
    for path, ident, _ in runs.values():
        require((path / 'summary.json').is_file(), 'Incomplete test evaluation')
        summarize(path, rows, ident, 'test')
    result = report('test', rows, {k: run[:2] for k, run in runs.items()})
    require(result['predictions'] == 10352 and result['failed'] == 1, 'Wrong test denominator')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('select', 'test', 'audit'))
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--shard', type=int, choices=range(4))
    args = parser.parse_args()
    if args.action == 'select':
        select()
    elif args.action == 'test':
        require(args.arm is not None and args.seed is not None, 'Missing test identity')
        test(args.arm, args.seed, args.device, args.shard)
    else:
        audit()
