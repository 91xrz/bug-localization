"""Resume the fixed single-seed experiment on two GPUs in dependency order."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import os
import subprocess
import sys
from time import strftime

from prepare_shared_lora import CFG, OUT, ROOT, read


def run(job, script, *args, gpu=None):
    log = OUT / 'logs' / (job + '.log')
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', RAYON_NUM_THREADS='4',
               TOKENIZERS_PARALLELISM='true')
    if gpu is not None:
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
    directory = 'analysis' if script == 'analyze' else 'experiments'
    cmd = [sys.executable, '-Bu', f'scripts/{directory}/{script}_shared_lora.py', *map(str, args)]
    print(strftime('%F %T'), 'begin', job, 'GPU', gpu, flush=True)
    with log.open('a') as out:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
    print(strftime('%F %T'), 'complete', job, flush=True)


def parallel(jobs):
    with ThreadPoolExecutor(2) as pool:
        workers = [pool.submit(run, *job, gpu=i) for i, job in enumerate(jobs)]
        for f in workers:
            f.result()


def pipeline(start, stop):
    phases = ['inputs', 'scores', 'kd', 'label', 'test']
    if phases.index(stop) < phases.index(start):
        raise ValueError('Invalid phase order')
    for phase in phases[phases.index(start):phases.index(stop)+1]:
        if phase == 'inputs':
            run('prepare', 'prepare', 'train', 'validation')
        elif phase == 'scores':
            for role in ('base', 'teacher'):
                parallel([(role+str(i), 'score', role, '--shards', 2, '--shard', i) for i in range(2)])
                run('audit_' + role, 'score', role, '--finalize')
        elif phase in ('kd', 'label'):
            if phase == 'kd':
                run('freeze', 'run', 'freeze')
                jobs = [[(s, lr) for s in CFG['seeds']] for lr in CFG['learning_rates']]
            else:
                seed = read(OUT / 'kd_selection.json')['selected']['seed']
                jobs = [[(seed, lr) for lr in CFG['learning_rates']]]
            for batch in jobs:
                parallel([(f'{phase}_{s}_{lr:.0e}', 'run', 'train', '--role', phase,
                           '--seed', s, '--lr', lr) for s, lr in batch])
            run('select_' + phase, 'run', 'select', '--role', phase)
        else:
            run('prepare_test', 'prepare', 'test')
            run('lock_test', 'run', 'lock-test')
            for arm in ('E0', 'E1', 'E3', 'E2', 'E4'):
                parallel([(arm+'_'+str(i), 'run', 'test', '--arm', arm, '--shards', 2, '--shard', i)
                          for i in range(2)])
                run('replay_' + arm, 'run', 'replay', '--arm', arm)
            run('analysis', 'analyze')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    choices = ('inputs', 'scores', 'kd', 'label', 'test')
    parser.add_argument('--start', choices=choices, default='inputs')
    parser.add_argument('--stop', choices=choices, default='test')
    args = parser.parse_args()
    (OUT / 'logs').mkdir(parents=True, exist_ok=True)
    with (OUT / 'controller.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pipeline(args.start, args.stop)
