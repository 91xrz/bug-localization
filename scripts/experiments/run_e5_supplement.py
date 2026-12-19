"""Run missing E5 supplements in order on two GPUs, or replay all tables without GPUs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/e5_supplement/v1'
NATIVE = OUT.parent / 'v2'
STAGES = ['p0', 'legacy', 'routes', 'blocks', 'bounds', 'depth', 'capacity', 'generators', 'ghrb']
FULL = ['routes', 'blocks', 'depth', 'capacity', 'generators']
SCRIPTS = {name: f'experiments/e5_{name}.py' for name in STAGES[-3:]}


def invoke(script, *args, gpu=None, name=None, folder=OUT):
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
               CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu))
    command = [sys.executable, '-Bu', 'scripts/' + script, *map(str, args)]
    if name:
        with (folder / 'logs' / (name + '.log')).open('a') as log:
            subprocess.run(command, check=True, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
    else:
        subprocess.run(command, check=True, cwd=ROOT, env=env)


def score(stage, native=False):
    if native:
        script = ['experiments/score_e5_native.py', stage]
    elif stage in ('p0', 'legacy', 'bounds'):
        return
    else:
        if stage == 'routes':
            invoke('experiments/prepare_e5_views.py', name='prepare')
        if stage in ('generators', 'ghrb'):
            invoke(SCRIPTS[stage], '--prepare', name='prepare_' + stage)
        script = [SCRIPTS[stage]] if stage in SCRIPTS else ['experiments/score_e5_views.py', stage]
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(invoke, *script, '--shard', i, gpu=i, name=stage + str(i),
                            folder=NATIVE if native else OUT) for i in (0, 1)]
        for job in jobs:
            job.result()


def analyze(stage, dest, native=False):
    if native:
        invoke('analysis/analyze_e5_native.py', stage, '--output', dest)
    elif stage in ('p0', 'legacy'):
        script = 'e5_supplement' if stage == 'p0' else 'e5_legacy'
        invoke(f'analysis/{script}.py', '--output', dest)
    elif stage in SCRIPTS:
        invoke(SCRIPTS[stage], '--analyze', dest)
    else:
        invoke('analysis/analyze_e5_views.py', stage, '--output', dest)


def check_tables(output):
    """Replay the companion analyses and verify the complete public CSV/JSON/SVG file set."""
    sys.path.insert(0, str(ROOT / 'scripts/analysis'))
    from plot_e5_weights import render
    from plot_e5_effects import render as effects
    docs = ROOT / 'docs/e5-supplement'
    invoke('analysis/e5_supplement.py', '--training-search', '--output', output/'costs')
    invoke('analysis/analyze_e5_views.py', 'bounds-history', '--output', output/'bounds-history')
    for stage in ('projects', 'robustness', 'max_gate', 'legacy_generators'):
        invoke('analysis/e5_' + stage + '.py', '--output', output/stage)
    (output/'batches').mkdir()
    invoke('experiments/check_e5_batches.py', '--analyze', output/'batches/batch-check.csv')
    run(FULL[0], FULL[-1], output/'native', False, native=True)
    invoke('analysis/e5_depth_effects.py', '--output', output/'depth_fixed')
    (output/'p0/grid.svg').write_text(render())
    (output/'effects').mkdir()
    (output/'effects/effects.svg').write_text(effects())
    destinations = {
        '.': ['effects'],
        'p0': ['p0', 'projects', 'costs'], 'p0/robustness': ['robustness'],
        'legacy': ['legacy', 'legacy_generators'],
        'numerics': ['batches'], 'numerics/incremental': [*FULL, 'max_gate'],
        'p1': ['native/routes', 'native/blocks', 'bounds', 'bounds-history'],
        'p2': ['native/depth', 'depth_fixed', 'native/capacity', 'native/generators', 'ghrb'],
    }
    expected = set()
    for folder, groups in destinations.items():
        for group in groups:
            for path in (output/group).iterdir():
                dest = docs/folder/path.name
                if dest in expected or path.read_bytes() != dest.read_bytes():
                    raise ValueError(f'Conflicting published file: {dest}')
                expected.add(dest)
    actual = {p for p in docs.rglob('*') if p.suffix in ('.csv', '.svg', '.json')}
    if expected != actual:
        raise ValueError(f'Unexpected publication inventory: {expected ^ actual}')
    print('Verified', len(expected), 'published files', flush=True)


def run(first, last, replay, first_scored, check=False, native=False):
    folder, stages = (NATIVE, FULL) if native else (OUT, STAGES)
    (folder / 'logs').mkdir(parents=True, exist_ok=True)
    with (folder / 'controller.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        output = replay or folder / 'analysis'
        output.mkdir(parents=True, exist_ok=True)
        for stage in stages[stages.index(first):stages.index(last)+1]:
            print(datetime.now().isoformat(), 'starting', stage, flush=True)
            if not replay and not (stage == first and first_scored):
                score(stage, native)
            # A partial analysis is never published. Replays of a completed stage must agree.
            with tempfile.TemporaryDirectory(dir=output) as work:
                temp = Path(work) / stage
                analyze(stage, temp, native)
                dest = output / stage
                if dest.exists():
                    if ({p.name: p.read_bytes() for p in dest.iterdir()} !=
                            {p.name: p.read_bytes() for p in temp.iterdir()}):
                        raise ValueError(f'Conflicting {stage} table, use a separate --replay directory')
                else:
                    temp.rename(dest)
            print(datetime.now().isoformat(), 'verified', stage, flush=True)
        if check:
            check_tables(output)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first', choices=STAGES)
    p.add_argument('--last', choices=STAGES)
    p.add_argument('--native', action='store_true', help='Independent production batches after incremental and spot checks')
    p.add_argument('--first-scored', action='store_true', help='Verify the first stage directly from its saved scores')
    p.add_argument('--replay', type=Path, help='CPU only. Write or check tables here.')
    p.add_argument('--check-tables', action='store_true', help='CPU only. Replay and compare every published data file.')
    args = p.parse_args()
    stages = FULL if args.native else STAGES
    first, last = args.first or stages[0], args.last or stages[-1]
    if first not in stages or last not in stages or stages.index(first) > stages.index(last):
        p.error('Stages must be in order')
    if args.check_tables:
        if args.native or args.first or args.last or args.replay or args.first_scored:
            p.error('--check-tables is an independent CPU replay of all stages')
        with tempfile.TemporaryDirectory() as work:
            run(first, last, Path(work), False, check=True)
    else:
        run(first, last, args.replay, args.first_scored, native=args.native)
