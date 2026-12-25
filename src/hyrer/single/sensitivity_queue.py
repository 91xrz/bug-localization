"""Schedule the three independent seeds on available GPUs, one job per GPU."""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from hyrer.config import ROOT, read_json
from .sensitivity_plan import (CACHE, DEFAULT, EXISTING, POINTS, RUNS, SEEDS, checkpoint,
                               prediction_folder, run_folder, run_for, validate_plan)
from .public import require


def jobs():
    """Finish the epoch curve first. Leave a batch of short evaluations at the end."""
    for run in RUNS:
        for seed in SEEDS:
            yield 'train', run, seed
        if run == DEFAULT:
            for point in ('reference', 'epoch_1', 'epoch_2', 'epoch_4', 'epoch_5'):
                for seed in SEEDS:
                    if (point, seed) != (DEFAULT, EXISTING[0]):
                        yield 'eval', point, seed
        elif run not in RUNS[-2:]:
            for seed in SEEDS:
                yield 'eval', run, seed
    for run in RUNS[-2:]:
        for seed in SEEDS:
            yield 'eval', run, seed


def destination(kind, name, seed):
    return (run_folder if kind == 'train' else prediction_folder)(name, seed)


def ready(kind, name, seed):
    if kind == 'train':
        return True
    return (checkpoint(name, seed).parent/'complete.json').is_file()


def status():
    total = 0
    points = int((prediction_folder(DEFAULT, EXISTING[0])/"complete.json").is_file())
    for kind, name, seed in jobs():
        folder = destination(kind, name, seed)
        done = (folder/'complete.json').exists()
        if kind == 'train':
            count = sum((p/'training.json').exists() for p in folder.glob('epoch*'))
            total += count
        else:
            count = sum(1 for _ in (folder/'cases').glob('*.json.gz'))
            points += int(done)
        if folder.exists() and not done:
            progress = folder/'progress.json'
            if progress.exists():
                row = read_json(progress)
                print(name, seed, 'epoch', row['epoch'], row['processed'], '/ 591', row['updated'])
            else:
                print(kind, name, seed, count, 'records')
    print(f'{total}/90 new epochs written, {points}/42 validation runs including the original.')
    for point in POINTS:
        values = []
        for seed in SEEDS:
            path = prediction_folder(point, seed)/'complete.json'
            if not path.exists():
                values.append('pending')
                continue
            rec = read_json(path)
            if (point, seed) == (DEFAULT, EXISTING[0]):
                rec = read_json(ROOT/'artifacts/single/selection/frozen.json')['metrics']['BLRanker']
            values.append(f"{rec['metrics']['MAP@10']:.6f}")
        if any(s != 'pending' for s in values):
            print(point, *values)


def launch(job, device):
    from .common import utc
    from .runner import free_device
    kind, name, seed = job
    if (destination(*job)/'complete.json').exists():
        return
    used = subprocess.check_output(['nvidia-smi', '-i', str(device), '--query-gpu=memory.used',
                                    '--format=csv,noheader,nounits'], text=True)
    if int(used) >= 600:
        free_device(device)
    if (destination(*job)/'complete.json').exists():
        return
    log = CACHE/'logs'/f'{kind}-{name}-{seed}.log'
    command = [sys.executable, '-B', '-m', f'hyrer.single.sensitivity_{kind}', name, str(seed)]
    print(utc(), 'GPU', device, *job, flush=True)
    with log.open('a') as stream:
        print(utc(), 'GPU', device, *command, file=stream, flush=True)
        ret = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                             env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)))
    require(ret.returncode == 0 and (destination(*job)/'complete.json').is_file(), log)
    print(utc(), 'Finished', *job, flush=True)


def schedule(devices):
    from .sensitivity_train import preflight
    from .supervision import lock
    require(devices and min(devices) >= 0 and len(set(devices)) == len(devices), 'Invalid GPU list')
    preflight()
    with lock(CACHE), ThreadPoolExecutor(max_workers=len(devices)) as pool:
        (CACHE/'logs').mkdir(exist_ok=True)
        pending = [job for job in jobs() if not (destination(*job)/'complete.json').is_file()]
        available = list(devices)
        active, failed = {}, []
        while pending or active:
            while available and (job := next((j for j in pending if ready(*j)), None)):
                pending.remove(job)
                device = available.pop(0)
                active[pool.submit(launch, job, device)] = (job, device)
            if not active:
                break
            for future in wait(active, return_when=FIRST_COMPLETED).done:
                job, device = active.pop(future)
                available.append(device)
                if (error := future.exception()) is not None:
                    print('Job failed', job, repr(error), flush=True)
                    failed.append(job)
        require(not pending and not failed, dict(failed=failed, blocked=pending))
        validate_plan(local=True)
        status()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--devices', nargs='+', type=int)
    mode.add_argument('--status', action='store_true')
    args = parser.parse_args()
    if args.status:
        status()
    else:
        schedule(args.devices)
