"""Isolated loopback-only llama.cpp service and replayable request ledger."""
from contextlib import contextmanager
import json
import os
import re
import socket
import subprocess
import time
import urllib.request

from .common import ROOT, digest, read, require, sealed, sha256_file, write

BINARY = ROOT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
MODELS = {
    'locagent': ('.runtime/locagent/Qwen2.5-Coder-7B-CL-Q4_K_M.gguf',
                 'dfd775b59f90314af78499db0f18e895cdd4a165e473364e8d8148e158fee687'),
    'agentless': ('models/Agentless-Qwen3-8B-Q4_K_M/Qwen3-8B-Q4_K_M.gguf',
                  '04a4fccaa436b373df3fdc0bc151b565eeb3ea210eb2677e8d17c8ee66a4a225'),
    'coder': ('models/RRL-Qwen2.5-Coder-7B-GGUF/Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf',
              '46caa6175bbef0b12ffe552f702fb3949cb72c11acc29fdc935e10640b57f5a9'),
}
CONTEXT = 32768


class ModelFailure(Exception):
    """Bounded model failure. I/O, data and process errors must propagate."""


class Client:
    def __init__(self, port, model):
        self.endpoint = f'http://127.0.0.1:{port}'
        self.model = model

    def post(self, route, payload=None, timeout=600):
        data = None if payload is None else json.dumps(payload).encode()
        request = urllib.request.Request(self.endpoint + route, data=data,
                                         headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def count(self, messages):
        prompt = self.post('/apply-template', {'messages': messages})['prompt']
        return len(self.post('/tokenize', {'content': prompt, 'add_special': True,
                                            'parse_special': True})['tokens'])

    def generate(self, path, messages, budget, **params):
        payload = dict(model=self.model, messages=messages, max_tokens=budget, seed=42,
                       temperature=0, stream=False, cache_prompt=True)
        payload.update(params)
        if path.exists():
            record = read(path)
            require(record['request'] == payload and record['sha256'] == digest(record['response']),
                    f'Different request or damaged response at {path}')
            response = record['response']
        else:
            count = self.count(messages)
            if count + budget > CONTEXT:
                raise ModelFailure(f'Prompt too long: {count}+{budget}>{CONTEXT}')
            response = self.post('/v1/chat/completions', payload)
            require(response['usage']['prompt_tokens'] == count, 'Server and tokenizer disagree')
            write(path, dict(request=payload, response=response, sha256=digest(response)))
        choice, = response['choices']
        content = choice['message'].get('content')
        if (choice['finish_reason'] != 'stop' or response.get('truncated') or
                choice['message'].get('tool_calls') or not content or not content.strip()):
            raise ModelFailure('Truncated, empty or unexpected model output')
        return content


@contextmanager
def local_server(folder, model, gpu, port):
    """Own exactly one child process. Never reuse or stop a pre-existing server."""
    name, checksum = MODELS[model]
    weights = (ROOT / name).resolve()
    binary_hash = sha256_file(BINARY)
    require(binary_hash == 'e31e5219a177dbac5356e6e2765bdb7ebc52fb42adfa84ba89e37f3ed75c5b33'
            and sha256_file(weights) == checksum, 'Local runtime or model changed')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', port))
    cmd = [str(BINARY), '-m', str(weights), '--alias', model, '--host', '127.0.0.1', '--port', str(port),
           '-c', str(CONTEXT), '-np', '1', '-ngl', '99', '--split-mode', 'none', '--fit', 'off',
           '-b', '1024', '-ub', '512', '-fa', 'off', '--cache-type-k', 'f16', '--cache-type-v', 'f16',
           '--no-context-shift', '--cache-ram', '512', '-t', '6', '-tb', '6', '--jinja', '-lv', '4']
    if model == 'agentless':
        cmd += ['--reasoning', 'off', '--chat-template-kwargs', '{"enable_thinking":false}']
    sealed(folder / 'server.json', dict(command=cmd, gpu=gpu, binary_sha256=binary_hash, model_sha256=checksum))
    log = folder / f'server-{time.time_ns()}.log'
    client = Client(port, model)
    with log.open('x') as stream:
        proc = subprocess.Popen(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)),
                                stdout=stream, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    props = client.post('/props', timeout=3)
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError(f'Local server did not start. Inspect {log}')
            logs = log.read_text(errors='replace')
            require(props['model_path'] == str(weights) and props['total_slots'] == 1 and
                    props['default_generation_settings']['n_ctx'] == CONTEXT and
                    re.search(r'offloaded (\d+)/\1 layers to GPU', logs) and 'CUDA0 KV buffer size' in logs
                    and re.search(r'graph splits\s*=\s*[12]\b', logs), f'Unexpected GPU placement: {log}')
            yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=60)
