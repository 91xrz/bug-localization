"""Launch an isolated, local BF16 Qwen3 server for GenLoc tool calling."""
import argparse
import json
import math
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


def gpu_log_evidence(log_text, model_layers, device_count, flash_attention):
    """Reject partial offload and excessive CPU/GPU graph boundaries."""
    layers = re.findall(r'offloaded (\d+)/(\d+) layers to GPU', log_text)
    if not layers or tuple(map(int, layers[-1])) != (model_layers, model_layers):
        raise RuntimeError('Full GenLoc GPU layer placement not verified')
    splits = re.findall(r'graph splits\s*=\s*(\d+)', log_text)
    flash_modes = re.findall(r'flash_attn\s*=\s*(\w+)', log_text)
    expected_flash = 'enabled' if flash_attention == 'on' else 'disabled'
    if (not splits or not 1 <= int(splits[-1]) <= device_count + 1
            or not flash_modes or flash_modes[-1] != expected_flash
            or not all(re.search(rf'CUDA{i} KV buffer size', log_text) for i in range(device_count))
            or not re.search(r'K \(f16\).*V \(f16\)', log_text)):
        raise RuntimeError('GenLoc GPU attention/KV placement not verified')
    return {'offloaded_layers': model_layers, 'total_layers': model_layers,
            'graph_splits': int(splits[-1]), 'flash_attention': flash_attention == 'on',
            'kv_cache': 'F16', 'device_count': device_count}


def prepare(start=False, visible_gpus='0', context=32768, port=8101,
            output='results/genloc/setup-20261120', *, split_mode='none',
            tensor_split=None, main_gpu=None, flash_attention='on', fit=None,
            batch_size=1024, verify_gpu=False):
    devices = visible_gpus.split(',')
    if not all(device.strip() for device in devices) or len(set(devices)) != len(devices):
        raise ValueError('Provide distinct, nonempty visible GPU identifiers')
    if split_mode not in ('none', 'layer') or flash_attention not in ('on', 'off'):
        raise ValueError('Unsupported GenLoc GPU splitting or attention policy')
    if fit not in (None, 'on', 'off') or batch_size < 1:
        raise ValueError('Invalid fit policy or batch size')
    if main_gpu is not None and not 0 <= main_gpu < len(devices):
        raise ValueError('Main GPU must index the visible GPU list')
    if tensor_split is not None:
        ratios = [float(part) for part in tensor_split.split(',')]
        if (split_mode != 'layer' or len(ratios) != len(devices)
                or not all(math.isfinite(part) and part > 0 for part in ratios)):
            raise ValueError('Layer tensor split requires one positive ratio per visible GPU')
    if verify_gpu and fit != 'off':
        raise ValueError('GPU placement verification requires --fit off')
    folder = PROJECT / output
    folder.mkdir(parents=True, exist_ok=True)
    source_manifest = PROJECT / 'models/BLAgent-Qwen3-8B-BF16/manifest.json'
    source = json.loads(source_manifest.read_text())
    model = Path(source['gguf_path'])
    server = PROJECT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
    if sha256_file(model) != source['gguf_sha256']:
        raise ValueError('Existing BF16 model checksum differs from its manifest')
    if sha256_file(server) != source['server_sha256']:
        raise ValueError('Existing llama.cpp binary checksum differs from its manifest')
    cmd = [str(server), '-m', str(model), '--alias', 'genloc-qwen3-8b-bf16',
           '--host', '127.0.0.1', '--port', str(port), '-c', str(context),
           '-np', '1', '-ngl', '99', '--split-mode', split_mode, '-b', str(batch_size),
           '-ub', '128', '-fa', flash_attention, '--cache-type-k', 'f16',
           '--cache-type-v', 'f16', '--no-context-shift', '--cache-ram', '1024',
           '-t', '8', '--jinja', '--reasoning', 'off',
           '--chat-template-kwargs', '{"enable_thinking":false}']
    for option, value in [('--tensor-split', tensor_split), ('--main-gpu', main_gpu), ('--fit', fit)]:
        if value is not None:
            cmd.extend([option, str(value)])
    if verify_gpu:
        cmd.extend(['-lv', '4'])
    record = {**source, 'slots': 1, 'per_slot_context': context,
              'source_manifest_sha256': sha256_file(source_manifest),
              'server_binary': str(server.resolve()), 'command': cmd,
              'cuda_visible_devices': visible_gpus,
              'inference_endpoint': f'http://127.0.0.1:{port}',
              'model_alias': 'genloc-qwen3-8b-bf16', 'thinking': False,
              'no_context_shift': True, 'flash_attention': flash_attention == 'on'}
    # Preserve the historical default manifest exactly; expanded settings are
    # recorded explicitly when selecting the new multi-GPU launch mode.
    if (split_mode, tensor_split, main_gpu, flash_attention, fit, batch_size, verify_gpu) != (
            'none', None, None, 'on', None, 1024, False):
        record.update(split_mode=split_mode, tensor_split=tensor_split, main_gpu=main_gpu,
                      fit=fit, batch_size=batch_size, gpu_layers=99,
                      kv_cache='F16', verify_gpu=verify_gpu)
    if verify_gpu:
        record['model_layers'] = json.loads((PROJECT / 'models/Qwen3-8B/config.json').read_text())['num_hidden_layers'] + 1
    target = folder / 'server_manifest.json'
    if target.exists() and json.loads(target.read_text()) != record:
        raise ValueError('Existing GenLoc server manifest differs; use a new output directory')
    write_json(target, record)
    if not start:
        print(target)
        return record
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', port)) == 0:
            raise ValueError(f'Port {port} already occupied; no existing process was changed')
    with (folder / 'server.log').open('a') as log:
        process = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=visible_gpus),
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    write_json(folder / 'server_process.json', {'pid': process.pid, 'command': cmd,
               'cuda_visible_devices': visible_gpus, 'manifest': str(target)})
    print(json.dumps({'pid': process.pid, 'manifest': str(target), 'endpoint': record['inference_endpoint']}), flush=True)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f'GenLoc server exited with code {process.returncode}; inspect server.log')
        try:
            with urllib.request.urlopen(record['inference_endpoint'] + '/props', timeout=2) as response:
                props = json.load(response)
            if props.get('total_slots') != 1 or props.get('default_generation_settings', {}).get('n_ctx') != context:
                raise ValueError('Server context/slot settings differ from requested configuration')
            if verify_gpu:
                try:
                    evidence = gpu_log_evidence((folder / 'server.log').read_text(errors='replace'),
                        record['model_layers'], len(devices) if split_mode == 'layer' else 1, flash_attention)
                    gpu_processes = subprocess.check_output(
                        ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader'], text=True)
                    active = [line for line in gpu_processes.splitlines()
                              if line.split(',')[0].strip() == str(process.pid)]
                    if len(active) != evidence['device_count']:
                        raise RuntimeError('GenLoc process not present on every configured GPU')
                    write_json(folder / 'gpu_verification.json', {
                        'status': 'verified', 'pid': process.pid, **evidence,
                        'gpu_processes': active, 'model_sha256': record['gguf_sha256'],
                        'server_sha256': record['server_sha256']})
                except Exception:
                    process.terminate()
                    raise
            write_json(folder / 'server_properties.json', props)
            print('GenLoc server ready', flush=True)
            return record
        except (OSError, TimeoutError):
            time.sleep(1)
    raise TimeoutError('Server still loading after 60 seconds; process remains available in server_process.json')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--visible-gpus', default='0')
    parser.add_argument('--context', type=int, default=32768)
    parser.add_argument('--port', type=int, default=8101)
    parser.add_argument('--output', default='results/genloc/setup-20261120')
    parser.add_argument('--split-mode', choices=['none', 'layer'], default='none')
    parser.add_argument('--tensor-split')
    parser.add_argument('--main-gpu', type=int)
    parser.add_argument('--flash-attention', choices=['on', 'off'], default='on')
    parser.add_argument('--fit', choices=['on', 'off'])
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--verify-gpu', action='store_true')
    args = parser.parse_args()
    prepare(args.start, args.visible_gpus, args.context, args.port, args.output,
            split_mode=args.split_mode, tensor_split=args.tensor_split, main_gpu=args.main_gpu,
            flash_attention=args.flash_attention, fit=args.fit,
            batch_size=args.batch_size, verify_gpu=args.verify_gpu)
