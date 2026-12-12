"""Prepare the author's pinned LocAgent 7B model and an isolated Q4_K_M server.

Uses the existing converter dependencies without changing the shared Python
environment. Quantization and a 16384-token context are local smoke adaptations.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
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
MODEL_REPO = 'czlll/Qwen2.5-Coder-7B-CL'
MODEL_REVISION = '28e5a47fc0436a8bd18999262eea7e0464341c23'
LLAMA_COMMIT = 'b2e5e9b28b2484fbf94b543432ece638996a8b97'
MODEL_ALIAS = 'locagent-qwen2.5-coder-7b-cl-q4km'
ROOT = PROJECT / '.runtime/locagent'
SOURCE = ROOT / 'model-hf'
CONVERTER = PROJECT / '.runtime/rrl-model-source/llama.cpp'
QUANTIZER = PROJECT / '.runtime/llama/b10549/llama-b10549/llama-quantize'
SERVER = PROJECT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
F16 = ROOT / 'Qwen2.5-Coder-7B-CL-F16.gguf'
GGUF = ROOT / 'Qwen2.5-Coder-7B-CL-Q4_K_M.gguf'
MODEL_FILES = [
    'README.md', 'added_tokens.json', 'config.json', 'generation_config.json',
    'merges.txt', 'model.safetensors.index.json', 'special_tokens_map.json',
    'tokenizer.json', 'tokenizer_config.json', 'vocab.json',
    *[f'model-{i:05d}-of-00004.safetensors' for i in range(1, 5)],
]
LFS_SHA256 = {
    'model-00001-of-00004.safetensors': '7ce1fdc92ee2288d6fca24d2e40057cbde0bfaf268ecdc2f0fa6ae3f1000b5a6',
    'model-00002-of-00004.safetensors': '294c51d366ce9835d133fba01699dcdfc6caaa18b831b7f97e7c7c1c962e40a2',
    'model-00003-of-00004.safetensors': 'deb06fac5682cdd90fc725975f5be1c2b1a9d97f809a641768fc29814e1457d0',
    'model-00004-of-00004.safetensors': '5aa6e5cbe642377fd441fb4e60e83cca96b2bcd9820e245b9ea06d94653f17f2',
    'tokenizer.json': 'fab42efe8d17406525a9154b728cf9e957629a8ed7ce997770efdd71128c6a1a',
}
BINARY_SHA256 = {
    CONVERTER / 'convert_hf_to_gguf.py': 'e38975e1c68d98ac1664dfd530616eb35c72294382a4dd873d4746b23f27779f',
    QUANTIZER: '17f14f98ce5fe7d4315b2619b486100e16f8eb9180e8b01dc28e6dcf1192d31f',
    SERVER: 'e31e5219a177dbac5356e6e2765bdb7ebc52fb42adfa84ba89e37f3ed75c5b33',
}


def sha256(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def write_json(path, record):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def prepare_download():
    os.environ.setdefault('HF_HUB_DISABLE_XET', '1')
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
    from huggingface_hub import snapshot_download
    SOURCE.mkdir(parents=True, exist_ok=True)
    manifest_path = SOURCE / 'manifest.json'
    if not manifest_path.exists():
        print('Downloading fixed author model revision:', MODEL_REVISION, flush=True)
        snapshot_download(MODEL_REPO, revision=MODEL_REVISION, local_dir=SOURCE,
                          allow_patterns=MODEL_FILES, token=False, max_workers=4)
    hashes = {name: sha256(SOURCE / name) for name in MODEL_FILES}
    for name, expected in LFS_SHA256.items():
        if hashes[name] != expected:
            raise ValueError('Author model checksum mismatch: ' + name)
    record = {'repository': MODEL_REPO, 'revision': MODEL_REVISION,
              'source_path': str(SOURCE), 'files_sha256': hashes,
              'source_bytes': sum((SOURCE / name).stat().st_size for name in MODEL_FILES),
              'original_config_and_tokenizer_unmodified': True,
              'allowed_files': MODEL_FILES, 'author_weights': True}
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != record:
        raise ValueError('Existing LocAgent source manifest differs')
    write_json(manifest_path, record)
    print('Author model download verified', flush=True)
    return record


def verify_gguf(path):
    """Check the author's extended RoPE and native chat template survived conversion."""
    probe = '''import json, sys
from pathlib import Path
from gguf import GGUFReader
reader = GGUFReader(sys.argv[1])
keys = ["general.architecture", "qwen2.block_count", "qwen2.context_length",
        "qwen2.rope.scaling.type", "qwen2.rope.scaling.factor", "qwen2.rope.freq_base",
        "tokenizer.chat_template"]
record = {key: reader.fields[key].contents() for key in keys}
record["tensor_count"] = len(reader.tensors)
record["token_count"] = len(reader.fields["tokenizer.ggml.tokens"].data)
print(json.dumps(record))
'''
    environment = dict(os.environ, PYTHONPATH=str(CONVERTER / 'gguf-py'))
    metadata = json.loads(subprocess.check_output([sys.executable, '-c', probe, str(path)],
                                                 env=environment, text=True))
    config = json.loads((SOURCE / 'config.json').read_text())
    tokenizer = json.loads((SOURCE / 'tokenizer_config.json').read_text())
    expected = {'general.architecture': 'qwen2', 'qwen2.block_count': config['num_hidden_layers'],
                'qwen2.context_length': config['max_position_embeddings'],
                'qwen2.rope.scaling.type': 'linear',
                'qwen2.rope.scaling.factor': config['rope_scaling']['factor'],
                'qwen2.rope.freq_base': config['rope_theta'],
                'tokenizer.chat_template': tokenizer['chat_template'],
                'token_count': config['vocab_size'],
                'tensor_count': len(json.loads((SOURCE / 'model.safetensors.index.json').read_text())['weight_map'])}
    for key, value in expected.items():
        if metadata[key] != value:
            raise ValueError(f'GGUF did not retain author metadata: {key}')
    template = metadata.pop('tokenizer.chat_template')
    metadata['native_chat_template_sha256'] = hashlib.sha256(template.encode()).hexdigest()
    metadata['native_chat_template_matches_source'] = True
    return metadata


def prepare_quantized(source_record):
    revision = subprocess.check_output(['git', '-C', str(CONVERTER), 'rev-parse', 'HEAD'], text=True).strip()
    if revision != LLAMA_COMMIT or subprocess.check_output(
            ['git', '-C', str(CONVERTER), 'status', '--porcelain'], text=True).strip():
        raise ValueError('llama.cpp converter checkout differs from frozen clean revision')
    for path, expected in BINARY_SHA256.items():
        if sha256(path) != expected:
            raise ValueError('Pinned converter/server/quantizer checksum mismatch: ' + str(path))
    manifest = ROOT / 'model_manifest.json'
    if manifest.exists():
        record = json.loads(manifest.read_text())
        if record['source_files_sha256'] != source_record['files_sha256'] or record['gguf_sha256'] != sha256(GGUF):
            raise ValueError('LocAgent converted model differs from manifest')
        if record['gguf_metadata'] != verify_gguf(GGUF):
            raise ValueError('LocAgent GGUF metadata differs from manifest')
        return record
    environment = dict(os.environ, PYTHONPATH=str(PROJECT / '.runtime/rrl-model-deps'),
                       CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='8',
                       HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    versions = json.loads(subprocess.check_output(
        [sys.executable, '-c', 'import json; from importlib.metadata import version; '
         'print(json.dumps({n:version(n) for n in ["torch","transformers","numpy","sentencepiece","protobuf"]}))'],
        env=environment, text=True))
    convert = [sys.executable, str(CONVERTER / 'convert_hf_to_gguf.py'), str(SOURCE),
               '--outfile', str(F16.with_suffix('.partial.gguf')), '--outtype', 'f16']
    if not F16.exists():
        print('Converting author weights to F16 GGUF', flush=True)
        with (ROOT / 'conversion.log').open('w') as log:
            subprocess.run(convert, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
        F16.with_suffix('.partial.gguf').replace(F16)
    quantize = [str(QUANTIZER), str(F16), str(GGUF.with_suffix('.partial.gguf')), 'Q4_K_M', '8']
    if GGUF.exists():
        raise ValueError('Unmanifested completed quantized output exists; review before reusing it')
    print('Quantizing F16 GGUF to Q4_K_M', flush=True)
    with (ROOT / 'quantization.log').open('w') as log:
        subprocess.run(quantize, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)
    GGUF.with_suffix('.partial.gguf').replace(GGUF)
    metadata = verify_gguf(GGUF)
    record = {'source_repository': MODEL_REPO, 'source_revision': MODEL_REVISION,
              'source_files_sha256': source_record['files_sha256'],
              'gguf_path': str(GGUF), 'gguf_sha256': sha256(GGUF), 'gguf_bytes': GGUF.stat().st_size,
              'intermediate_f16_sha256': sha256(F16), 'quantization': 'Q4_K_M',
              'gguf_metadata': metadata,
              'llama_commit': LLAMA_COMMIT, 'conversion_dependencies': versions,
              'converter_sha256': BINARY_SHA256[CONVERTER / 'convert_hf_to_gguf.py'],
              'quantizer_sha256': BINARY_SHA256[QUANTIZER], 'server_sha256': BINARY_SHA256[SERVER],
              'convert_command': convert, 'quantize_command': quantize,
              'adaptation': 'Author CL fine-tuned 7B weights, locally quantized; not original precision inference'}
    write_json(manifest, record)
    return record


def request_json(endpoint, path, payload=None, timeout=10):
    request = urllib.request.Request(endpoint + path,
        data=None if payload is None else json.dumps(payload).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def start_server(model_record, *, output, port=8106, context=16384, gpu_layers=26, visible_gpu='1'):
    if not 1 <= port <= 65535 or context < 512 or gpu_layers < 0:
        raise ValueError('Invalid server port/context/GPU layers')
    if ',' in visible_gpu or not visible_gpu.strip():
        raise ValueError('This isolated smoke server uses one visible GPU')
    folder = PROJECT / output
    folder.mkdir(parents=True, exist_ok=True)
    with socket.socket() as sock:
        if sock.connect_ex(('127.0.0.1', port)) == 0:
            raise ValueError(f'Port {port} already occupied; existing process left intact')
    endpoint = f'http://127.0.0.1:{port}'
    model_layers = json.loads((SOURCE / 'config.json').read_text())['num_hidden_layers'] + 1
    gpu_memory_before = subprocess.check_output(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free', '--format=csv,noheader'], text=True)
    command = [str(SERVER), '-m', str(GGUF), '--alias', MODEL_ALIAS,
        '--host', '127.0.0.1', '--port', str(port), '-c', str(context), '-np', '1',
        '-ngl', str(gpu_layers), '--split-mode', 'none', '--fit', 'off',
        '-b', '256', '-ub', '64', '-fa', 'off', '--cache-type-k', 'f16', '--cache-type-v', 'f16',
        '--no-context-shift', '--cache-ram', '256', '-t', '6', '-tb', '6', '--jinja', '-lv', '4']
    record = {**model_record, 'model_alias': MODEL_ALIAS, 'endpoint': endpoint,
              'inference_endpoint': endpoint, 'command': command, 'context': context,
              'slots': 1, 'cuda_visible_devices': visible_gpu, 'gpu_layers_requested': gpu_layers,
              'model_layers': model_layers, 'gpu_only': gpu_layers >= model_layers,
              'flash_attention': False, 'kv_cache': 'F16', 'no_context_shift': True,
              'adaptation': 'Author 7B CL weights; local Q4_K_M and limited context; GPU placement recorded separately',
              'server_binary': str(SERVER), 'created_at': datetime.now(timezone.utc).isoformat()}
    manifest = folder / 'server_manifest.json'
    if manifest.exists():
        raise ValueError('Use a new output folder; existing server manifest is preserved')
    write_json(manifest, record)
    with (folder / 'server.log').open('w') as log:
        process = subprocess.Popen(command, cwd=PROJECT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=visible_gpu), stdout=log,
            stderr=subprocess.STDOUT, start_new_session=True)
    try:
        write_json(folder / 'server_process.json', {'pid': process.pid, 'command': command,
                   'endpoint': endpoint, 'cuda_visible_devices': visible_gpu})
        print(f'LocAgent server starting: pid={process.pid}, endpoint={endpoint}', flush=True)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'LocAgent server exited {process.returncode}; inspect {folder / "server.log"}')
            try:
                props = request_json(endpoint, '/props', timeout=2)
            except (OSError, TimeoutError):
                time.sleep(1)
                continue
            if props.get('total_slots') != 1 or props.get('default_generation_settings', {}).get('n_ctx') != context:
                raise ValueError('LocAgent context/slot settings differ from requested configuration')
            logs = (folder / 'server.log').read_text(errors='replace')
            offloads = re.findall(r'offloaded (\d+)/(\d+) layers to GPU', logs)
            if not offloads or int(offloads[-1][0]) != min(gpu_layers, int(offloads[-1][1])):
                raise ValueError('Requested GPU layer placement was not confirmed')
            if not re.search(r'flash_attn\s*=\s*disabled', logs) or not re.search(r'K \(f16\).*V \(f16\)', logs):
                raise ValueError('F16 KV/disabled flash attention not confirmed')
            graph_splits = re.findall(r'graph splits\s*=\s*(\d+)', logs)
            if gpu_layers >= model_layers and (not graph_splits or not 1 <= int(graph_splits[-1]) <= 2
                    or not re.search(r'CUDA0 KV buffer size', logs)):
                raise ValueError('Unexpected CPU/GPU graph splitting for full layer offload')
            gpu_processes = subprocess.check_output(
                ['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,used_memory', '--format=csv,noheader'], text=True)
            active = [line for line in gpu_processes.splitlines() if line.split(',')[0].strip() == str(process.pid)]
            if gpu_layers and not active:
                raise ValueError('LocAgent PID is absent from GPU process list')
            write_json(folder / 'server_properties.json', props)
            write_json(folder / 'gpu_verification.json', {'status': 'verified', 'pid': process.pid,
                'offloaded_layers': int(offloads[-1][0]), 'total_layers': int(offloads[-1][1]),
                'gpu_processes': active, 'flash_attention': False, 'kv_cache': 'F16',
                'graph_splits': int(graph_splits[-1]) if graph_splits else None,
                'gpu_memory_before': gpu_memory_before,
                'gpu_memory_after_load': subprocess.check_output(
                    ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free', '--format=csv,noheader'], text=True)})
            payload = {'model': MODEL_ALIAS, 'messages': [{'role': 'user', 'content': 'Reply with exactly OK.'}],
                       'max_tokens': 32, 'temperature': 0, 'seed': 7}
            memory_samples = []
            with ThreadPoolExecutor(max_workers=1) as pool:
                response_task = pool.submit(request_json, endpoint, '/v1/chat/completions', payload, 180)
                while True:
                    memory_samples.append(subprocess.check_output(
                        ['nvidia-smi', '--query-gpu=index,uuid,memory.used,memory.free', '--format=csv,noheader'], text=True))
                    if response_task.done():
                        break
                    time.sleep(0.5)
                response = response_task.result()
            content = response.get('choices', [{}])[0].get('message', {}).get('content')
            if not content or not response.get('usage', {}).get('completion_tokens', 0):
                raise ValueError('LocAgent smoke response has no generated text/tokens')
            write_json(folder / 'api_smoke.json', {'request': payload, 'response': response,
                       'status': 'passed', 'generated_content': content,
                       'gpu_memory_samples_during_generation': memory_samples})
            print('LocAgent ready; real API generation passed: ' + content, flush=True)
            return record
        raise TimeoutError('LocAgent loading exceeds 60s; startup failed')
    except BaseException:
        # Only this call's child is stopped. Successful startup leaves it for
        # the experiment runner; every failed ready/GPU/API check releases it.
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-only', action='store_true')
    parser.add_argument('--start', action='store_true')
    parser.add_argument('--output', default='results/locagent/setup-20261209')
    parser.add_argument('--port', type=int, default=8106)
    parser.add_argument('--context', type=int, default=16384)
    parser.add_argument('--gpu-layers', type=int, default=26)
    parser.add_argument('--visible-gpu', default='1')
    args = parser.parse_args()
    source = prepare_download()
    if args.download_only:
        return
    model = prepare_quantized(source)
    if args.start:
        start_server(model, output=args.output, port=args.port, context=args.context,
                     gpu_layers=args.gpu_layers, visible_gpu=args.visible_gpu)
    print(json.dumps({'gguf_path': model['gguf_path'], 'gguf_sha256': model['gguf_sha256']}, indent=2))


if __name__ == '__main__':
    main()
