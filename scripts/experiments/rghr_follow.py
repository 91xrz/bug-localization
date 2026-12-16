"""Allow a second validation worker to consume each sealed NoF batch cache for P90."""
from pathlib import Path
import time
from types import SimpleNamespace

import rghr_rerank as rg


def follow():
    bundle = rg.Bundle('validation')
    first = rg.OUTPUT / 'controlled1/NoF/validation'
    second = rg.OUTPUT / 'controlled1/P90/validation'
    args = SimpleNamespace(split='validation', audit=False, run='controlled1', method='P90',
                           selection_sha=rg.sha(rg.OUT / 'validation.json'), device='cuda:0',
                           code_sha=rg.sha(Path(rg.__file__)))
    students = rg.Students(bundle, args.device)
    start = time.monotonic()
    # The primary worker remains responsible for finalizing and auditing both runs.
    # Leave its last reports to that worker so the two never write the same result.
    guard = first / 'cases' / f"{bundle.selected[-20]['position']:04d}.json"
    rg.require((second / 'prefetch.json').exists(), 'Run the complete P90 prefetch first')
    for i, meta in enumerate(bundle.selected):
        upstream = first / 'cases' / f"{meta['position']:04d}.json"
        while not upstream.exists():
            if guard.exists() or time.monotonic() - start > 1800:
                return
            time.sleep(.5)
        if guard.exists():
            return
        row = rg.sealed(upstream)
        rg.require(row['position'] == meta['position'] and row['status'] == 'ok', 'Incomplete NoF scores')
        rg.process(bundle, students, meta, args, second)
        if (i+1) % 20 == 0:
            print(f'P90 {i+1} cases in {time.monotonic()-start:.1f}s', flush=True)


if __name__ == '__main__':
    follow()
