"""Schedule complete, pre-fetched reports on one or two available local GPUs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import fcntl
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import rghr_rerank as rg


def eligible(text):
    """nvidia-smi CSV with physical id, UUID, available MiB."""
    cards = []
    for line in text.strip().splitlines():
        number, uuid, free = (v.strip() for v in line.split(','))
        if int(number) in (0, 1) and int(free) >= 8192:
            cards.append((int(number), uuid))
    return sorted(cards)


def wait_devices():
    while True:
        csv = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free',
                                       '--format=csv,noheader,nounits'], text=True)
        devices = eligible(csv)
        if devices:
            return devices
        print('Waiting for a local GPU with 8192 MiB free.', flush=True)
        time.sleep(30)


def distribute(jobs, n):
    """Never split one query's batches across two workers, including duplicate reports."""
    groups = {}
    for query, meta, receipt in jobs:
        groups.setdefault(query, []).append((meta, receipt))
    shares = [[] for _ in range(n)]
    load = [0] * n
    def weight(items):
        return sum(1 + r['added_chunks'] for _, r in items)
    for items in sorted(groups.values(), key=weight, reverse=True):
        i = min(range(n), key=load.__getitem__)
        shares[i].extend(items)
        load[i] += weight(items)
    for part in shares:
        part.sort(key=lambda x: x[0]['position'])
    return shares


def worker(config):
    args, (index, uuid), part, folder = config
    os.environ.update(CUDA_VISIBLE_DEVICES=uuid, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    bundle = rg.Bundle(args.split, args)
    students = rg.Students(bundle, 'cuda:0')
    started = time.monotonic()
    for i, (meta, receipt) in enumerate(part, 1):
        try:
            row = rg.process(bundle, students, meta, args, folder)
            rg.require(row['input_sha256'] == receipt['input_sha256']
                       and row['lineage']['upstream_sha256'] == receipt['upstream_sha256'],
                       'Mismatch against prefetched evidence')
        except Exception as exc:
            rg.save(folder / 'pending' / f"{meta['position']:04d}.{time.time_ns()}.json",
                    {'position': meta['position'], 'status': 'pending', 'device': index,
                     'error': type(exc).__name__, 'details': str(exc), 'code_sha256': args.code_sha})
            raise
        if i % 20 == 0 or i == len(part):
            print(f"GPU {index} scored {i}/{len(part)} in {time.monotonic()-started:.1f}s", flush=True)
    return {'physical_device': index, 'uuid': uuid, 'positions': [m['position'] for m, _ in part],
            'seconds': time.monotonic()-started, 'peak_allocated_mib': students.peak_mib()}


def dispatch(args, folder):
    args.audit, args.limit, args.device = False, None, 'cuda:0'
    if args.split == 'test':
        rg.verify_confirmation(args)
    args.code_sha, args.selection_sha = rg.sha(Path(rg.__file__)), rg.sha(rg.OUT/f'{args.split}.json')
    path = folder / 'prefetch.json'
    while not path.is_file():
        print('Waiting for the sealed prefetch summary.', flush=True)
        time.sleep(15)
    prefetch = rg.sealed(path)
    bundle = rg.Bundle(args.split, args)
    rg.require(all(prefetch[k] == getattr(args, k) for k in ('split', 'run', 'method', 'lock_sha256'))
               and prefetch['selection_sha256'] == args.selection_sha and prefetch['manifest'] == bundle.manifest,
               'Prefetch run, selection or model mismatch')
    receipts = {c['position']: c for c in prefetch['cases']}
    rg.require(len(receipts) == len(prefetch['cases']) == len(bundle.selected)
               and receipts.keys() == {r['position'] for r in bundle.selected}, 'Incomplete prefetch')
    jobs = []
    for meta in bundle.selected:
        n = meta['position']
        receipt = receipts[n]
        filename = f'{n:04d}.json'
        rg.require(receipt['upstream_sha256'] == rg.sha(rg.OUT/'rankings'/args.run/filename), 'Changed ranking')
        case = folder / 'cases' / filename
        if case.exists():
            row = rg.sealed(case)
            rg.require(row['input_sha256'] == receipt['input_sha256']
                       and row['lineage'].get('lock_sha256') == args.lock_sha256,
                       'Resume input or lock differs')
            continue
        _, inp, _ = bundle.input(meta)
        jobs.append((rg.digest(inp.get('query', '')), meta, receipt))
    print(f'Prepared {len(jobs)} remaining reports of {len(bundle.selected)}.', flush=True)
    if args.check_only:
        return
    if jobs:
        cards = wait_devices()
        groups = distribute(jobs, len(cards))
        configs = [(args, gpu, part, folder) for gpu, part in zip(cards, groups) if part]
        print('Assigned reports per device', [(gpu[0], len(part)) for _, gpu, part, _ in configs], flush=True)
        with ProcessPoolExecutor(max_workers=len(configs), mp_context=multiprocessing.get_context('spawn')) as pool:
            schedules = list(pool.map(worker, configs))
        rg.seal(folder / 'dispatch' / f'{time.time_ns()}.json', {'prefetch_sha256': rg.sha(path),
                  'scheduler_sha256': rg.sha(Path(__file__)), 'workers': schedules})
    # Replay the normal entrypoint over all sealed rows, in its original report/seed order.
    cmd = [sys.executable, '-B', rg.__file__, '--split', args.split, '--run', args.run, '--method', args.method]
    if args.split == 'test':
        cmd += ['--lock', str(args.lock), '--lock-sha256', args.lock_sha256]
    for options in ([], ['--audit']):
        subprocess.run(cmd + options, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--method', required=True)
    parser.add_argument('--split', choices=('validation', 'test'), required=True)
    parser.add_argument('--lock', type=Path)
    parser.add_argument('--lock-sha256')
    parser.add_argument('--check-only', action='store_true', help='CPU preflight only')
    args = parser.parse_args()
    rg.require(all(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.@+=-]*', x) for x in (args.run, args.method)),
               'Unsafe run or method')
    folder = rg.OUTPUT / args.run / args.method / args.split
    if args.check_only:
        dispatch(args, folder)
        return
    if args.split == 'test':
        args.limit = None
        rg.verify_confirmation(args)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder/'dispatch.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        dispatch(args, folder)


if __name__ == '__main__':
    main()
