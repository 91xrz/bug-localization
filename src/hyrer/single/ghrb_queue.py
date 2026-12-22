"""Run only additional Java rerankers, leaving all published scores intact."""
import argparse
from datetime import datetime
import hashlib
from pathlib import Path
import subprocess
from time import sleep

from hyrer.config import ROOT, read_json


CONFIG = ROOT/'configs/ghrb-supplement.json'
PLAN = read_json(CONFIG)
EXTRA = tuple(PLAN['rerankers'])
GROUP = PLAN['name']
JAVA = ROOT/'artifacts/single/predictions/S3/ghrb'


def checksum(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def preflight():
    if (PLAN['split'], PLAN['mode'], PLAN['reference'], PLAN['epoch'], EXTRA) != (
            'ghrb', 'S3', 'E5-20261203', 3, ('0.6B', 'E1-20261203', '4B')):
        raise ValueError('Unregistered supplementary model or split')
    for rel, expected in PLAN['input_sha256'].items():
        if checksum(ROOT/rel) != expected:
            raise ValueError(f'Frozen input differs from the original experiment: {rel}')
    original = read_json(ROOT/'results/blranker/manifest.json')['sha256']
    for rel in ('configs/blranker.yaml', 'configs/blranker-analysis.yaml',
                'results/blranker/audit/model-files.csv', 'results/blranker/audit/identities.csv',
                'results/blranker/cases/ghrb-metrics.csv',
                'results/blranker/rq4/transfer.csv'):
        if checksum(ROOT/rel) != original[rel]:
            raise ValueError(f'Changed published input: {rel}')
    base = ROOT/'artifacts/work/retrieval/S3/ghrb'
    cohort = read_json(base/'complete.json')
    refs = read_json(ROOT/'data/splits/ghrb.json')['samples']
    prior = read_json(JAVA/PLAN['reference']/'complete.json')
    if not (len(refs) == cohort['success'] == prior['success'] == PLAN['reports'] == 134
            and cohort['failed'] == prior['failed'] == 0):
        raise ValueError('Incomplete original GHRB cohort')
    for row, ref, digest in zip(cohort['rows'], refs, prior['case_sha256'], strict=True):
        name = f"{ref['dataset_row']:04d}.json.gz"
        if (ref['dataset_row'] != row['row'] or
                checksum(base/'inputs'/name) != row['candidate'] or
                checksum(JAVA/PLAN['reference']/'cases'/name) != digest):
            raise ValueError(f'Changed GHRB candidate or E5 score: {name}')
    print('Verified original split, frozen inputs, E1 weights and all 134 E5 cases.', flush=True)


def wait_for_resources(model, device):
    # Keep the waiting process lightweight when memory is under heavy pressure.
    # Model loading first maps the CPU checkpoint, then copies it to CUDA.
    required = 12 if model == '4B' else 5
    while True:
        available = next(int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:')) / 2**20
        if available >= required:
            state = subprocess.check_output(['nvidia-smi', '-i', str(device),
                '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
            used, busy = map(int, state.strip().split(','))
            if used < 600 and busy < 15:
                return
            detail = f'GPU {device}: {used} MiB, {busy}%'
        else:
            detail = f'host RAM available {available:.2f} GiB, waiting for {required} GiB'
        print(datetime.now().astimezone().isoformat(timespec='seconds'), model, detail, flush=True)
        sleep(30)


def run(device):
    preflight()
    for name in EXTRA:
        marker = JAVA/name/'complete.json'
        if marker.exists():
            print('Found completed run', name, flush=True)
            continue
        wait_for_resources(name, device)
        from .runner import PY, execute
        execute('eval-S3-ghrb-'+name, [PY, '-m', 'hyrer.single.infer', 'S3', 'ghrb', name],
                marker, device)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', type=int, default=1)
    parser.add_argument('--check', action='store_true')
    options = parser.parse_args()
    if options.check:
        preflight()
    else:
        run(options.device)
