"""Stream sealed RGHR rankings to a small CPU pool to prefetch frozen-C evidence."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import multiprocessing
from pathlib import Path
import re
import time

import rghr_rerank as rg

# Each child inherits the verified, CPU-only bundle from the Linux parent.
BUNDLE = None
ARGS = None


def prepare(meta):
    start = time.monotonic()
    path = rg.OUT / 'rankings' / ARGS.run / f"{meta['position']:04d}.json"
    _, original, prior = BUNDLE.input(meta)
    try:
        inp, _ = rg.proposal(BUNDLE, meta, ARGS, original, prior, path)
    except FileExistsError:
        # A concurrent C job wrote the exact same immutable evidence first.
        # Re-check every evidence digest rather than accepting a racing write.
        inp, _ = rg.proposal(BUNDLE, meta, ARGS, original, prior, path)
    changed = set(inp['new_order']) - set(original['new_order'])
    added = sum(d['file_path'] in changed for d in inp['documents'])
    return {'position': meta['position'], 'upstream_sha256': rg.sha(path), 'input_sha256': rg.digest(inp),
            'added_files': len(changed), 'added_chunks': added, 'status': inp['status']}, time.monotonic() - start


def available(path):
    return path.is_file() and path.with_suffix('.sha256').is_file() and path.with_suffix('.sha256').stat().st_size >= 64


def run(args):
    global BUNDLE, ARGS
    rg.require(args.run != 'frozen' and args.method != 'B0', 'Only changed candidate evidence needs prefetch')
    rg.require(all(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.@+=-]*', x) for x in (args.run, args.method)),
               'Invalid run or method')
    rg.require(args.limit is None or args.limit > 0, 'Invalid limit')
    rg.require(args.idle_timeout > 0, 'Positive timeout required')
    ARGS = args
    BUNDLE = rg.Bundle(args.split, args)
    # Keep only the report and evidence metadata required for prefetch.
    BUNDLE.entries = {p: {k: entry[k] for k in (*rg.ID, 'status', 'input_file', 'prior_file',
                                                'input_sha256', 'prior_sha256')}
                      for p, entry in BUNDLE.entries.items()}
    todo = {m['position']: m for m in BUNDLE.selected[:args.limit]}
    target = len(todo)
    ready, running = {}, {}
    root = rg.OUT / 'rankings' / args.run
    start = last = time.monotonic()
    process_seconds = 0.
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('fork')) as pool:
        while todo or running:
            for pos in list(todo):
                if len(running) >= args.workers * 2:
                    break
                if available(root / f'{pos:04d}.json'):
                    running[pool.submit(prepare, todo.pop(pos))] = pos
            if not running:
                if time.monotonic() - last > args.idle_timeout:
                    raise TimeoutError(f'Upstream rankings pending: {len(todo)}. First positions {list(todo)[:8]}')
                time.sleep(2)
                continue
            done, _ = wait(running, timeout=2, return_when=FIRST_COMPLETED)
            for future in done:
                pos = running.pop(future)
                record, elapsed = future.result()
                rg.require(pos == record['position'] and pos not in ready, 'Mismatched prefetch report')
                ready[pos] = record
                process_seconds += elapsed
                last = time.monotonic()
                if len(ready) % 25 == 0 or len(ready) == target:
                    print(f"Prepared {len(ready)}/{target} reports in {last - start:.1f}s", flush=True)
    rg.require(len(ready) == target, 'Incomplete prefetch')
    if args.split == 'test':
        rg.verify_confirmation(args)
    suffix = f'.first{args.limit}' if args.limit else ''
    folder = rg.OUTPUT / args.run / args.method / args.split
    summary = {'run': args.run, 'method': args.method, 'split': args.split, 'lock_sha256': args.lock_sha256,
               'manifest': BUNDLE.manifest, 'selection_sha256': rg.sha(rg.OUT / f'{args.split}.json'),
               'reports': target, 'cases': [ready[k] for k in sorted(ready)]}
    rg.seal(folder / f'prefetch{suffix}.json', summary)
    print(f"Worker seconds {process_seconds:.2f}, wall seconds {time.monotonic()-start:.2f}, "
          f"new files {sum(r['added_files'] for r in ready.values())}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--split', required=True, choices=('pilot', 'train', 'validation', 'test'))
    ap.add_argument('--workers', type=int, choices=(2, 3, 4), default=3)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--lock', type=Path)
    ap.add_argument('--lock-sha256')
    ap.add_argument('--idle-timeout', type=int, default=1800)
    run(ap.parse_args())
