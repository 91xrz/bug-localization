"""Prepare the pinned local Qwen3-8B Q4_K_M server without changing other jobs."""
import argparse
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time
import urllib.request

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.batch import write_json
from bug_localization.snapshot import sha256_file


def prepare(start=False, output='results/agentless/setup-20261209-gpu-v2'):
    if (PROJECT / 'results/agentless/PAUSED_BY_USER.json').exists():
        raise RuntimeError('Agentless remains paused; resume requires a user instruction')
    folder = PROJECT / output
    folder.mkdir(parents=True, exist_ok=True)
    source_manifest = PROJECT / 'models/BLAgent-Qwen3-8B-BF16/manifest.json'
    source = json.loads(source_manifest.read_text())
    model = PROJECT / 'models/Agentless-Qwen3-8B-Q4_K_M/Qwen3-8B-Q4_K_M.gguf'
    server = PROJECT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
    quantizer = PROJECT / '.runtime/llama/b10549/llama-b10549/llama-quantize'
    if sha256_file(Path(source['gguf_path'])) != source['gguf_sha256']:
        raise ValueError('Source BF16 weights differ from their existing manifest')
    if sha256_file(server) != source['server_sha256']:
        raise ValueError('Server binary differs from pinned llama.cpp')
    cmd = [str(server), '-m', str(model), '--alias', 'agentless-qwen3-8b-q4km',
           '--host', '127.0.0.1', '--port', '8105', '-c', '32768', '-np', '1',
           '-ngl', '99', '--split-mode', 'none', '--fit', 'off', '-b', '512',
           '-ub', '128', '-fa', 'off', '--cache-type-k', 'f16', '--cache-type-v', 'f16',
           '--no-context-shift', '--cache-ram', '1024', '-t', '8', '-tb', '8',
           '--jinja', '--reasoning', 'off', '--chat-template-kwargs', '{"enable_thinking":false}', '-lv', '4']
    model_layers = json.loads((PROJECT / 'models/Qwen3-8B/config.json').read_text())['num_hidden_layers'] + 1
    record = {'gguf_path': str(model.resolve()), 'gguf_sha256': sha256_file(model),
              'source_model_sha256': source['gguf_sha256'],
              'source_files_sha256': source['source_files_sha256'],
              'source_manifest_sha256': sha256_file(source_manifest),
              'server_sha256': sha256_file(server), 'server_binary': str(server),
              'quantizer_sha256': sha256_file(quantizer), 'llama_commit': source['llama_commit'],
              'precision': 'Q4_K_M quantized locally from existing Qwen3-8B BF16',
              'kv_cache': 'F16', 'flash_attention': False, 'max_graph_splits': 2,
              'slots': 1, 'per_slot_context': 32768,
              'cuda_visible_devices': '0', 'gpu_layers': 99, 'model_layers': model_layers,
              'gpu_only': True, 'thinking': False,
              'no_context_shift': True, 'model_alias': 'agentless-qwen3-8b-q4km',
              'inference_endpoint': 'http://127.0.0.1:8105', 'command': cmd}
    target = folder / 'server_manifest.json'
    if target.exists() and json.loads(target.read_text()) != record:
        raise ValueError('Existing Agentless server manifest differs')
    write_json(target, record)
    if not start:
        return record
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', 8105)) == 0:
            raise ValueError('Agentless port already occupied; leave existing process intact')
    with (folder / 'server.log').open('a') as log:
        process = subprocess.Popen(cmd, cwd=PROJECT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'), stdout=log, stderr=subprocess.STDOUT,
            start_new_session=True)
    write_json(folder / 'server_process.json', {'pid': process.pid, 'command': cmd})
    deadline = time.monotonic() + 55
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'Agentless server exited {process.returncode}; inspect server.log')
        try:
            with urllib.request.urlopen(record['inference_endpoint'] + '/props', timeout=2) as response:
                props = json.load(response)
            if props.get('total_slots') != 1 or props['default_generation_settings']['n_ctx'] != 32768:
                raise RuntimeError('Server context/slots differ')
            log_text = (folder / 'server.log').read_text(errors='replace')
            matches = re.findall(r'offloaded (\d+)/(\d+) layers to GPU', log_text)
            if not matches or tuple(map(int, matches[-1])) != (model_layers, model_layers):
                process.terminate()
                raise RuntimeError('Full GPU layer placement not verified; stopped Agentless server')
            splits = re.findall(r'graph splits\s*=\s*(\d+)', log_text)
            flash_modes = re.findall(r'flash_attn\s*=\s*(\w+)', log_text)
            if (not splits or not 1 <= int(splits[-1]) <= record['max_graph_splits']
                    or not flash_modes or flash_modes[-1] != 'disabled'
                    or not re.search(r'CUDA0 KV buffer size', log_text)
                    or not re.search(r'K \(f16\).*V \(f16\)', log_text)):
                process.terminate()
                raise RuntimeError('Unexpected CPU/GPU graph splitting; stopped Agentless server')
            gpu_processes = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader'], text=True)
            active = [line for line in gpu_processes.splitlines() if line.split(',')[0].strip() == str(process.pid)]
            if not active:
                process.terminate()
                raise RuntimeError('Agentless process is absent from GPU process list')
            write_json(folder / 'gpu_verification.json', {
                'status': 'verified', 'pid': process.pid, 'offloaded_layers': model_layers,
                'total_layers': model_layers, 'gpu_processes': active,
                'flash_attention': False, 'kv_cache': 'F16', 'graph_splits': int(splits[-1]),
                'model_sha256': record['gguf_sha256'], 'server_sha256': record['server_sha256']})
            write_json(folder / 'server_properties.json', props)
            print('Agentless server ready', flush=True)
            return record
        except OSError:
            time.sleep(1)
    raise TimeoutError('Server still loading; process metadata retained')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--output', default='results/agentless/setup-20261209-gpu-v2')
    args = parser.parse_args()
    record = prepare(args.start, args.output)
    print(json.dumps({k: record[k] for k in ('model_alias', 'inference_endpoint', 'gguf_sha256')}, indent=2))
