"""Run or audit the two expanded file predictors without reading labels or scores."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
from functools import partial
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))

from bug_localization import external_top10 as top
from bug_localization import complete_top10 as continuation
from bug_localization.recovery.common import ROOT, digest, read, reports, require, sealed, sha256_file, write
from bug_localization.recovery.inference import BINARY, CONTEXT, MODELS, Client, ModelFailure

OUT = ROOT / '.runtime/external-top10-v1'
BINARY_SHA = 'e31e5219a177dbac5356e6e2765bdb7ebc52fb42adfa84ba89e37f3ed75c5b33'


@contextmanager
def server(folder, method, gpu, port, *, spec=None):
    """One private loopback process. Independent slots share the model, never report histories."""
    spec = top.CFG[method] if spec is None else spec
    model, slots = spec['model'], spec['slots']
    path, checksum = MODELS[model]
    weights = (ROOT / path).resolve()
    require(sha256_file(BINARY) == BINARY_SHA and sha256_file(weights) == checksum, 'Model or binary changed')
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(('127.0.0.1', port))
    free = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-gpu=memory.free',
                                    '--format=csv,noheader,nounits'], text=True)
    require(int(free.strip()) >= 21000, 'GPU busy, insufficient free memory')
    cmd = [str(BINARY), '-m', str(weights), '--alias', model, '--host', '127.0.0.1', '--port', str(port),
           '-c', str(CONTEXT * slots), '-np', str(slots), '-ngl', '99', '--split-mode', 'none',
           '--fit', 'off', '-fa', 'off', '-b', '2048', '-ub', '512', '-t', '6', '-tb', '6',
           '--no-context-shift', '--no-kv-unified', '--cache-ram', '0', '--jinja', '--offline', '-lv', '4']
    if method == 'agentless':
        cmd += ['--reasoning', 'off', '--chat-template-kwargs', '{"enable_thinking":false}']
    sealed(folder / 'server.json', dict(command=cmd, gpu=gpu, model_sha256=checksum, binary_sha256=BINARY_SHA))
    log = folder / f'server-{time.time_ns()}.log'
    client = Client(port, model)
    with log.open('x') as stream:
        child = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                 stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while child.poll() is None and time.monotonic() < deadline:
                try:
                    props = client.post('/props', timeout=3)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f'Server unavailable. Inspect {log}')
            logs = log.read_text(errors='replace')
            require(props['model_path'] == str(weights) and props['total_slots'] == slots
                    and props['default_generation_settings']['n_ctx'] == CONTEXT
                    and re.search(r'offloaded (\d+)/\1 layers to GPU', logs)
                    and 'CUDA0 KV buffer size' in logs
                    and re.search(r'graph splits\s*=\s*[12]\b', logs), f'Unexpected GPU placement: {log}')
            yield client
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=60)


def run_case(folder, method, dataset, row, slot, client=None, *, localize=None):
    """Also reconstruct every request, page boundary and prediction offline on replay."""
    case = folder / dataset / f'{row["position"]:04d}'
    final = case / 'prediction.json'
    old = read(final) if final.exists() else None
    ledger = {}
    calls = {}
    usage = dict(prompt_tokens=0, completion_tokens=0)

    def count(messages):
        key = digest(messages)
        if key not in ledger:
            if old is None:
                require(client is not None, f'Incomplete prediction at {case}')
                ledger[key] = client.count(messages)
            else:
                ledger[key] = old['counts'][key]
        return ledger[key]

    def ask(stage, messages, grammar):
        path = case / (stage + '.json')
        tokens = count(messages)
        if tokens + top.BUDGET > CONTEXT:
            raise ModelFailure('No space for the complete prompt and generation budget')
        if client is None or old is not None:
            require(path.is_file(), f'Missing saved call at {path}')
        # Client.generate rechecks request equality and response digest before reusing any call.
        transport = client or Client(0, top.CFG[method]['model'])
        try:
            return transport.generate(path, messages, top.BUDGET, grammar=grammar, id_slot=slot)
        finally:
            if path.exists():
                calls[stage] = sha256_file(path)
                stats = read(path)['response']['usage']
                require(stats['prompt_tokens'] == tokens, 'Prompt length changed')
                for name in usage:
                    usage[name] += stats[name]

    try:
        result = dict(status='ok', **(localize or top.localize)(method, dataset, row, ask, count))
    except ModelFailure as exc:
        result = dict(status='failed', error=str(exc))
    result.update(report=row, method=method, calls=calls, counts=ledger, **usage)
    if old is not None or client is None:
        require(old == result, f'Changed prediction at {final}')
    else:
        write(final, result)
    return sha256_file(final)


def execute(args, method, *, complete_lists=False):
    folder = args.output / method
    jobs = [(d, r) for d in top.CFG['datasets'] for r in reports(d)]
    manifest = dict(config=top.CFG, method=method, reports_sha256=digest(jobs),
                    adapter_sha256=sha256_file(Path(top.__file__)), model_sha256=MODELS[top.CFG[method]['model']][1])
    localize = top.localize
    if complete_lists:
        require(read(folder / 'manifest.json') == manifest, 'Initial protocol changed')
        checksums = read(folder / 'complete.json')
        require(len(checksums) == len(jobs), 'Missing first-pass predictions')
        localize = partial(continuation.localize, folder, checksums)
        manifest.update(initial_sha256=digest(checksums), continuation_sha256=sha256_file(Path(continuation.__file__)))
        folder = args.output / 'continue' / method
    if args.replay:
        require(read(folder / 'manifest.json') == manifest, 'Run settings changed')
    else:
        sealed(folder / 'manifest.json', manifest)
    slots = top.CFG[method]['slots']
    start = time.monotonic()

    def process(client):
        def worker(slot):
            checksums = {}
            for i in range(slot, len(jobs), slots):
                dataset, row = jobs[i]
                pos = row['position']
                checksums[f'{dataset}/{pos:04d}'] = run_case(folder, method, dataset, row, slot, client,
                                                             localize=localize)
                if slot == 0 and (i % (10 * slots) == 0 or args.limit):
                    print(method, dataset, 'slot 0 at', i+1, '/', len(jobs),
                          'seconds', round(time.monotonic()-start, 1), flush=True)
            return checksums

        with ThreadPoolExecutor(slots) as pool:
            records = {k: v for batch in pool.map(worker, range(slots)) for k, v in batch.items()}
        require(len(records) == len(jobs), 'Missing predictions')
        if not args.limit:
            if args.replay:
                require(read(folder / 'complete.json') == records, 'Predictions changed')
            else:
                sealed(folder / 'complete.json', records)
        print(method, 'verified' if args.replay else 'completed', len(records), flush=True)

    if args.limit:
        jobs = jobs[:args.limit]
    if args.replay:
        process(None)
    else:
        with (folder / 'run.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.wait_free:
                print('Waiting for an idle GPU', args.gpu, flush=True)
                while subprocess.check_output(['nvidia-smi', '-i', str(args.gpu), '--query-compute-apps=pid',
                                               '--format=csv,noheader'], text=True).strip():
                    time.sleep(20)
            with server(folder, method, args.gpu, args.port) as client:
                process(client)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method', choices=['cosil', 'agentless', 'both'], default='both')
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--gpu', type=int, default=1)
    parser.add_argument('--port', type=int, default=18132)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--wait-free', action='store_true', help='Wait for other GPU computations to finish')
    parser.add_argument('--complete-lists', action='store_true', help='Continue only the short first-pass rankings')
    parser.add_argument('--replay', action='store_true')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit must be positive')
    for name in (['cosil', 'agentless'] if args.method == 'both' else [args.method]):
        execute(args, name, complete_lists=args.complete_lists)
