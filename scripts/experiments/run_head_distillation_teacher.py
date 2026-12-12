"""Run the frozen8B teacher on final77 only after the student selection is locked."""
import argparse
import copy
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from pilot_c3_joint import PROMPT, ServerGenerator, infer
from run_head_distillation import now, read, save
from bug_localization.blagent_runtime import request_json
from bug_localization.snapshot import sha256_file

OUT = ROOT / 'results/head_distillation/20261128_v1'


def run(out, gpu):
    locked = out / 'selection_locked.json'
    if not locked.exists():
        raise ValueError('Lock student and all controls before running final teacher evaluation')
    if gpu != read(locked)['benchmark_device']['physical_gpu']:
        raise ValueError('Final teacher must use the same benchmark GPU as the student')
    inputs_path = out / 'test_inputs.json'
    if sha256_file(inputs_path) != read(out / 'test_baseline_verification.json')['inputs_sha256']:
        raise ValueError('Final inputs changed')
    rows = read(inputs_path)
    cfg = {'generation_model': 'models/Qwen3-8B', 'inference_endpoint': 'http://127.0.0.1:8120',
           'server_manifest': 'models/BLAgent-Qwen3-8B-BF16/manifest.json', 'server_slots': 1,
           'max_context_tokens': 32768, 'max_new_tokens': 2048, 'max_calls': 2, 'seed': 42, 'request_timeout': 600}
    folder = out / 'test_teacher'
    folder.mkdir(parents=True, exist_ok=True)
    with socket.socket() as probe:
        probe.bind(('127.0.0.1', 8120))
    manifest = read(ROOT / cfg['server_manifest'])
    binary = ROOT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
    if sha256_file(binary) != manifest['server_sha256']:
        raise ValueError('Unexpected teacher server build')
    memory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'], text=True)
    free = {int(a): int(b) for a, b in (line.split(',') for line in memory.splitlines())}
    if free[gpu] < 22000:
        raise RuntimeError('Teacher GPU is not free')
    command = [str(binary), '-m', manifest['gguf_path'], '--alias', 'blagent-qwen3-8b-bf16', '--host', '127.0.0.1',
               '--port', '8120', '-c', '32768', '-np', '1', '-ngl', '99', '-b', '512', '-ub', '128', '-fa', 'off',
               '--cache-type-k', 'f16', '--cache-type-v', 'f16', '--cont-batching', '--no-context-shift',
               '--cache-ram', '256', '-t', '6']
    protocol = {'settings': cfg, 'physical_gpu': gpu, 'concurrency': 1, 'prompt': PROMPT,
                'selection_sha256': sha256_file(locked), 'inputs_sha256': sha256_file(inputs_path),
                'server_command': command, 'program_sha256': sha256_file(Path(__file__)),
                'scope': 'Final77 only after development selection; complete report; failures zero; no fallback'}
    if (folder / 'protocol.json').exists() and read(folder / 'protocol.json') != protocol:
        raise ValueError('Frozen final teacher protocol changed')
    save(folder / 'protocol.json', protocol)
    with (folder / 'server.log').open('a') as log:
        proc = subprocess.Popen(command, cwd=ROOT, env={**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu)},
                                stdout=log, stderr=subprocess.STDOUT)
        save(folder / 'server_process.json', {'pid': proc.pid, 'command': command, 'gpu': gpu})
        try:
            save(folder / 'status.json', {'stage': 'loading_model', 'updated_at': now()})
            for _ in range(240):
                if proc.poll() is not None:
                    raise RuntimeError('Teacher server exited')
                try:
                    request_json(cfg['inference_endpoint'], '/health', timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError('Teacher loading timeout')
            generator = ServerGenerator(ROOT, cfg)
            save(folder / 'model_identity.json', generator.identity)
            records = []
            for row in rows:
                case = folder / 'cases' / f"{row['position']:04d}"
                case.mkdir(parents=True, exist_ok=True)
                path = case / 'record.json'
                if path.exists():
                    record = read(path)
                    if record['id'] != row['id'] or record['inputs_sha256'] != protocol['inputs_sha256']:
                        raise ValueError('Teacher checkpoint input differs')
                else:
                    started = time.monotonic()
                    record = {'position': row['position'], 'id': row['id'], 'repository': row['repository'],
                              'inputs_sha256': protocol['inputs_sha256'], 'ranking': []}
                    if not row['upstream_ok']:
                        record.update(status='upstream_failed', error='Inherited source failure')
                    else:
                        g = copy.copy(generator)
                        g.start_case(case)
                        try:
                            head, reason = infer(g, row['query'], row['head'], row['evidence'], case)
                        except ValueError as exc:
                            if not any(part in str(exc) for part in ('exact candidate permutation', 'context overflow',
                                                                    'exhausted the output budget', 'Empty model response')):
                                raise
                            record.update(status='failed', error=str(exc))
                        else:
                            record.update(status='ok', ranking=head + row['tail'], reasoning=reason, calls=g.calls)
                    record['elapsed_seconds'] = time.monotonic() - started
                    save(path, record)
                records.append(record)
                save(folder / 'predictions.json', records)
                save(folder / 'status.json', {'stage': 'running', 'processed': len(records), 'selected': len(rows),
                     'failed': sum(r['status'] != 'ok' for r in records), 'updated_at': now()})
                print('teacher', len(records), '/77', records[-1]['status'], flush=True)
            save(folder / 'status.json', {'stage': 'completed', 'processed': len(records),
                 'failed': sum(r['status'] != 'ok' for r in records), 'updated_at': now()})
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
            save(folder / 'server_release.json', {'released': True, 'pid': proc.pid, 'returncode': proc.returncode, 'updated_at': now()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--gpu', type=int, default=1)
    args = parser.parse_args()
    run(args.output.resolve(), args.gpu)
