"""Dispatch each paired run to two separate GPUs. Test workers require the development lock."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import os
from queue import Empty, Queue
import subprocess
import sys

from train_shared_mixed import ARMS, LOCK, OUT, ROOT, SEEDS, require, verify


def jobs(stage):
    if stage == 'train':
        yield [('E1', SEEDS[1], index) for index in (0, 1)]
        for index in (0, 1):
            for arm in ('E5', 'E6'):
                yield [(arm, seed, index) for seed in SEEDS]
    elif stage == 'diagnose':
        for arm in ARMS:
            yield [(arm, seed, 'diagnose') for seed in SEEDS]
    else:
        from evaluate_shared_mixed import test_inputs
        _, runs = test_inputs()
        # A shared queue keeps either device productive if the other is busy.
        yield [(a, s, f'shard{i}') for (a, s), (_, _, model) in runs.items()
               if model is not None for i in range(4)]
        yield [(a, s, None) for a, s in runs]


def run(gpu, job):
    arm, seed, index = job
    if index == 'diagnose':
        script = 'diagnose_shared_mixed.py'
        cmd = ['score']
        name = f'diagnose_{arm}_{seed}'
    elif index is None or isinstance(index, str):
        script = 'evaluate_shared_mixed.py'
        cmd = ['test']
        name = f'test_{arm}_{seed}'
        if index is not None:
            cmd += ['--shard', index.removeprefix('shard')]
            name += f'_{index}'
    else:
        script = 'train_shared_mixed.py'
        cmd = ['train', '--index', str(index)]
        name = f'train_{arm}_{seed}_grid{index}'
    cmd = [sys.executable, '-Bu', str(ROOT / 'scripts/experiments' / script), *cmd,
           '--arm', arm, '--seed', str(seed)]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OPENBLAS_NUM_THREADS='1',
               OMP_NUM_THREADS='4', RAYON_NUM_THREADS='4', TOKENIZERS_PARALLELISM='true')
    print(f'{datetime.now().isoformat()} start {name} {gpu}', flush=True)
    with (OUT / 'logs' / (name + '.log')).open('a') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print(f'{datetime.now().isoformat()} done {name} {gpu}', flush=True)


def worker(gpu, queue):
    while True:
        try:
            job = queue.get_nowait()
        except Empty:
            return
        run(gpu, job)


def main(stage):
    verify()
    require(LOCK.is_file() == (stage != 'train'), 'Wrong selection state')
    (OUT / 'logs').mkdir(exist_ok=True)
    with (OUT / 'controller.lock').open('a') as handle, ThreadPoolExecutor(2) as pool:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for batch in jobs(stage):
            queue = Queue()
            for job in batch:
                queue.put(job)
            list(pool.map(worker, [0, 1], [queue, queue]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('train', 'test', 'diagnose'))
    main(parser.parse_args().stage)
