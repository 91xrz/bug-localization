"""One offline entry point for the registered single-route experiment, including CPU replay."""
import argparse
import os
from pathlib import Path
import subprocess
from time import sleep, time

from hyrer.config import read_json
from hyrer.data.snapshot import sha256_file
from hyrer.evaluation.protocol import SWEProtocol
from hyrer.retrieval.embeddings import digest
from .common import CFG, EXP, ROOT, RUN, WORK, SIZES, SPLITS, reports, save, receipt, check
from .external import RUNS
from .fairness import SOURCE
from .inventory import inputs
from .runner import PY, execute, LOG
from .status import refresh
from .supervision import lock

SMOKE = ROOT/'artifacts/smoke'
FILTERS = ROOT/'results/blranker/audit/filtering.csv'


def module(name, *args):
    return [PY, '-m', 'hyrer.single.'+name, *args]


def precheck():
    check(SWEProtocol().counts == {s: SIZES[s] for s in SPLITS[:-1]}, 'SWE selection')
    check(EXP['main'] == 'E5-20261203' and EXP['epoch'] == 3 and EXP['seeds'] == [20261203, 20261204]
          and EXP['teacher'] == 'models/Qwen3-Reranker-4B'
          and CFG['retrieval']['exclude_tests'] and CFG['retrieval']['backend'] == 'local_exact_cosine',
          'Registration changed')
    roots = [ROOT/d for d in ('repos', 'datasets/GHRB_sources', 'datasets/swe_bench_formatted',
                              'datasets/ghrb_formatted')]
    models = [ROOT/CFG['retrieval']['model_path'], *(ROOT/'models'/('Qwen3-Reranker-'+m)
                                                  for m in EXP['capacity'])]
    for path in roots + models:
        check(path.is_dir(), f'Missing local input {path}')
    for path in models:
        check((path/'tokenizer.json').is_file() and any(path.glob('*.safetensors')), path)
    if not (WORK/'fairness/complete.json').is_file():
        for methods in RUNS.values():
            for locations in methods.values():
                for location in locations:
                    check((SOURCE/location).is_dir(), f'Missing archived prediction lists {location}')
    protected = [ROOT/p for p in ('models', 'repos', 'datasets', 'results/rq1', 'results/rq2',
                                  'results/rq3', 'results/rq4', 'results/rq5')]
    protected.extend([SOURCE, Path(os.environ.get('BLR_LEGACY', ROOT/'artifacts/legacy-embeddings'))])
    for target in (RUN, WORK, ROOT/'cache', LOG, ROOT/'results/blranker'):
        check(not any(target.resolve().is_relative_to(old.resolve()) or
                      old.resolve().is_relative_to(target.resolve()) for old in protected), target)
    if (WORK/'inventory/complete.json').exists():
        verify_inventory()
    print('Checked local inputs, fixed split and output isolation', ROOT, flush=True)


def verify_inventory():
    summary = read_json(WORK/'inventory/complete.json')
    check(summary['config_sha256'] == digest(CFG) and summary['success'] == sum(SIZES.values())
          and not summary['failed'], 'Stale inventory')
    source = iter(inputs())
    for split in SPLITS:
        rows = reports(split)
        for saved in rows:
            ref = next(source)
            check(all(ref[k] == saved[k] for k in ref), (split, ref['dataset_row']))
        ids = [(r['query_sha256'], r['labels_sha256'], r['snapshot_sha256']) for r in rows]
        check(digest(ids) == summary['stats'][split]['selection'], split)
    check(next(source, None) is None, 'Extra dataset rows')


def preparation(device, second):
    execute('inventory', module('inventory'), WORK/'inventory/complete.json')
    if not (WORK/'inventory/label-audit.json.gz').exists() or not FILTERS.exists():
        subprocess.run(module('filters'), check=True)
    execute('external-reuse', module('external'), WORK/'external-reuse/complete.json')
    execute('fairness', module('fairness'), WORK/'fairness/complete.json')
    if not all((SMOKE/(s+'.json')).is_file() for s in ('flask','requests')):
        subprocess.run(module('smoke', '--fixtures'), check=True)
    for name in ('flask', 'requests'):
        target = SMOKE/(name+'.json')
        execute('smoke-'+name, [PY, 'scripts/preprocess.py', '--single-route', '--config',
                'configs/blranker.yaml', '--report', SMOKE/(name+'.txt'), '--repository', SMOKE/name,
                '--output', target], target, device)
    execute('legacy-check', module('legacy'), WORK/'legacy-check.json')
    for split in SPLITS:
        execute('chunks-'+split, module('chunks', split), WORK/'chunks'/f'{split}.json')
        execute('s3-'+split, ['bash', 'scripts/blranker_index.sh', 'S3', split],
                WORK/'retrieval/S3'/split/'complete.json', device)
    execute('smoke', module('smoke'), WORK/'smoke.json')
    execute('online-preflight', module('preflight'), WORK/'online-preflight.json', device)
    audit_retrieval('S3', force=False)
    execute('supervision', [PY, 'scripts/train.py', '--single-experiment', '--prepare'],
            RUN/'supervision/protocol.json', second)
    execute('audit-supervision', module('audit', 'supervision'), WORK/'audit/supervision.json')
    audit = read_json(WORK/'audit/supervision.json')
    source = RUN/'supervision'
    proof = read_json(source/'protocol.json')
    check(audit['config_sha256'] == digest(CFG) and audit['protocol_sha256'] == sha256_file(source/'protocol.json')
          and proof['base_sha256'] == sha256_file(source/'base/complete.json')
          and proof['teacher_sha256'] == sha256_file(source/'teacher/complete.json')
          and proof['pairs_sha256'] == sha256_file(source/'pairs.json.gz')
          and audit['eligible'] == proof['eligible_reports'] and audit['pairs'] == proof['pair_count'],
          'Previously sealed supervision changed')


def audit_retrieval(mode, force):
    for split in SPLITS if mode == 'S3' else ('test',):
        path = WORK/'audit'/f'{mode}-{split}.json'
        if force:
            subprocess.run(module('audit', mode, split), check=True)
        else:
            execute('audit-'+mode+'-'+split, module('audit', mode, split), path)
        audit = read_json(path)
        check(audit['config_sha256'] == digest(CFG) and audit['success'] == SIZES[split] and
              not audit['failed'] and audit['cohort_sha256'] ==
              sha256_file(WORK/'retrieval'/mode/split/'complete.json'), path)


def queues(action, devices):
    running = []
    errors = []
    def finish():
        for command, process in running:
            if process.wait():
                errors.append(command)
        running.clear()
        check(not errors, ('Queue failed', errors))
    for lane in (0, 1):
        if action == 'evaluate_queue' and lane == 1:
            # Manual queues have tmux exit markers. The one-click path launches
            # its own child, so check that process before starting a dependent lane.
            while not (RUN/'selection/frozen.json').is_file():
                if not running or running[0][1].poll() is not None:
                    finish()
                    check((RUN/'selection/frozen.json').is_file(), 'Development lock was not written')
                    break
                sleep(5)
        command = module(action, str(lane), '--device', str(devices[lane % len(devices)]))
        running.append((command, subprocess.Popen(command)))
        if len(devices) == 1:
            finish()
    finish()


def analyze(verify):
    if verify:
        verify_inventory()
        subprocess.run(module('audit', 'supervision'), check=True)
    for mode in EXP['prefix_modes']:
        audit_retrieval(mode, force=verify)
    LOG.mkdir(exist_ok=True, parents=True)
    with (LOG/'analysis.log').open('a') as log:
        subprocess.run(module('analysis'), stdout=log, stderr=subprocess.STDOUT, check=True)
    refresh()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--devices', nargs='+', type=int, default=[0, 1],
                   help='One or two physical GPU indices. Online comparisons all use the first.')
    g = p.add_mutually_exclusive_group()
    g.add_argument('--check', action='store_true', help='CPU-only local input and path checks')
    g.add_argument('--prepare-only', action='store_true', help='Stop after the one shared supervision')
    g.add_argument('--analysis', action='store_true', help='CPU-only replay and paired statistics')
    g.add_argument('--verify', action='store_true', help='Also verify every cosine and training pair from scratch')
    opt = p.parse_args()
    check(1 <= len(opt.devices) <= 2 and len(set(opt.devices)) == len(opt.devices)
          and min(opt.devices) >= 0, 'Specify one or two different GPU indices')
    if opt.check:
        precheck()
        return
    with lock(WORK/'locks/workflow'):
        started = time()
        if not (opt.analysis or opt.verify):
            precheck()
            preparation(opt.devices[0], opt.devices[-1])
            if opt.prepare_only:
                return
            queues('runner', opt.devices)
            queues('evaluate_queue', opt.devices)
        analyze(opt.verify)
        save(WORK/'runs/workflow.json', receipt(started, options=vars(opt), success=4, failed=0))
        print('Verified all four question tables under results/blranker', flush=True)


if __name__ == '__main__':
    main()
