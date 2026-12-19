"""Auditable, local-only text generation for Agentless file localization."""
import json
from pathlib import Path
import re
import time
from urllib.parse import urlparse

from hyrer.data.batch import write_json
from hyrer.retrieval.embeddings import digest
from hyrer.baselines.genloc_runtime import request_json
from hyrer.data.snapshot import sha256_file


class SampleFailure(ValueError):
    """A completed inference attempt cannot produce a valid sample."""


def validate_gpu_policy(manifest, embedding_config):
    layers = manifest.get('model_layers', 0)
    if (not manifest.get('gpu_only') or layers <= 0 or manifest.get('gpu_layers', 0) < layers
            or not manifest.get('cuda_visible_devices')
            or not embedding_config.get('device', '').startswith('cuda')
            or manifest.get('flash_attention') is not False
            or manifest.get('kv_cache') != 'F16' or manifest.get('max_graph_splits') != 2):
        raise ValueError('Agentless requires all generation layers and embeddings on GPU; CPU inference is disabled')
    command = manifest.get('command', [])
    if '--no-kv-offload' in command or '-nkvo' in command:
        raise ValueError('Agentless attention and KV cache must remain on GPU')
    for flag, expected in [('-fa', 'off'), ('--cache-type-k', 'f16'), ('--cache-type-v', 'f16')]:
        if (command.count(flag) != 1 or command.index(flag) + 1 >= len(command)
                or command[command.index(flag) + 1] != expected):
            raise ValueError('Pinned CUDA build requires non-flash attention and F16 KV to avoid CPU fallback')


class LocalGenerator:
    def __init__(self, project, config):
        self.project = Path(project)
        self.config = config
        self.endpoint = config['inference_endpoint'].rstrip('/')
        parsed = urlparse(self.endpoint)
        if (parsed.scheme != 'http' or parsed.hostname not in ('127.0.0.1', 'localhost')
                or parsed.path or parsed.username or parsed.password or parsed.query or parsed.fragment):
            raise ValueError('Agentless requires a local HTTP server root')
        manifest_path = self.project / config['server_manifest']
        manifest = json.loads(manifest_path.read_text())
        validate_gpu_policy(manifest, config['embedding'])
        gpu_proof = json.loads((manifest_path.parent / 'gpu_verification.json').read_text())
        if (gpu_proof['status'] != 'verified' or
                gpu_proof['offloaded_layers'] != manifest['model_layers'] or
                gpu_proof['total_layers'] != manifest['model_layers'] or
                gpu_proof.get('flash_attention') is not False or gpu_proof.get('kv_cache') != 'F16' or
                not 1 <= gpu_proof.get('graph_splits', 0) <= manifest['max_graph_splits'] or
                gpu_proof['model_sha256'] != manifest['gguf_sha256'] or
                gpu_proof['server_sha256'] != manifest['server_sha256']):
            raise ValueError('GPU placement verification differs from Agentless server identity')
        log_text = (manifest_path.parent / 'server.log').read_text(errors='replace')
        splits = re.findall(r'graph splits\s*=\s*(\d+)', log_text)
        flash_modes = re.findall(r'flash_attn\s*=\s*(\w+)', log_text)
        if (not splits or int(splits[-1]) != gpu_proof['graph_splits']
                or not flash_modes or flash_modes[-1] != 'disabled'
                or not re.search(r'CUDA0 KV buffer size', log_text)
                or not re.search(r'K \(f16\).*V \(f16\)', log_text)):
            raise ValueError('GPU graph evidence differs from running server log')
        process = Path('/proc') / str(gpu_proof['pid'])
        command = (process / 'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
        environment = (process / 'environ').read_bytes().split(b'\0')
        if (command != manifest['command'] or
                ('CUDA_VISIBLE_DEVICES=' + manifest['cuda_visible_devices']).encode() not in environment):
            raise ValueError('Running Agentless service differs from verified GPU configuration')
        props = request_json(self.endpoint, '/props', timeout=10)
        if Path(props['model_path']).resolve() != Path(manifest['gguf_path']).resolve():
            raise ValueError('Agentless server model differs')
        if sha256_file(Path(manifest['gguf_path'])) != manifest['gguf_sha256']:
            raise ValueError('Agentless GGUF checksum differs')
        if (props.get('total_slots') != 1 or
                props['default_generation_settings']['n_ctx'] != config['max_context_tokens'] or
                not manifest['no_context_shift'] or manifest['thinking'] is not False):
            raise ValueError('Agentless server settings differ')
        self.model_alias = manifest['model_alias']
        self.identity = {
            'backend': 'llama.cpp-local-chat-completions',
            'model_alias': self.model_alias,
            'model_sha256': manifest['gguf_sha256'],
            'source_model_sha256': manifest['source_model_sha256'],
            'server_sha256': manifest['server_sha256'],
            'server_manifest_sha256': sha256_file(manifest_path),
            'precision': manifest['precision'], 'kv_cache': manifest['kv_cache'],
            'execution': 'all_layers_gpu', 'gpu_layers': manifest['model_layers'],
            'flash_attention': False, 'max_graph_splits': manifest['max_graph_splits'],
            'cuda_visible_devices': manifest['cuda_visible_devices'],
            'max_context_tokens': config['max_context_tokens'],
            'temperature': 0, 'seed': config['seed'], 'thinking': False,
            'file_max_new_tokens': 300, 'irrelevant_max_new_tokens': 2048,
            'context_policy': 'native template and tokenizer; reject overflow; no truncation',
        }
        self.folder = None
        self.calls = 0

    def start_case(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.calls = 0

    def complete(self, messages, stage):
        if stage not in ('files', 'irrelevant') or self.folder is None:
            raise ValueError('Invalid Agentless generation stage')
        budget = 300 if stage == 'files' else 2048
        self.calls += 1
        if self.calls > 2:
            raise ValueError('Agentless file localization allows exactly two generation calls')
        request = {'messages': messages, 'stage': stage, 'max_new_tokens': budget,
                   'temperature': 0, 'identity': digest(self.identity)}
        key = digest(request)
        target = self.folder / f'call_{self.calls:03d}.json'
        if target.exists():
            previous = json.loads(target.read_text())
            if previous['request'] != request or previous['request_sha256'] != key:
                raise ValueError('Agentless request checkpoint identity differs')
            if previous['status'] == 'ok':
                if digest(previous['server_response']) != previous['response_sha256']:
                    raise ValueError('Cached generation response checksum differs')
                choices = previous['server_response'].get('choices', [])
                if (len(choices) != 1 or choices[0].get('finish_reason') != 'stop' or
                        previous['response'] != choices[0]['message'].get('content')):
                    raise ValueError('Cached response differs from original model completion')
                return previous['response']
            if previous['status'] == 'failed':
                raise SampleFailure(previous['error'])
            # An interrupted/transport attempt has no committed completion.
            history = self.folder / 'interrupted_calls'
            history.mkdir(exist_ok=True)
            target.replace(history / f'{target.stem}_{time.time_ns()}.json')
        payload = {'model': self.model_alias, 'messages': messages,
                   'max_tokens': budget, 'temperature': 0, 'seed': self.config['seed'],
                   'stream': False, 'top_k': 0, 'top_p': 1, 'min_p': 0,
                   'repeat_penalty': 1.0, 'cache_prompt': True,
                   'chat_template_kwargs': {'enable_thinking': False}}
        started = time.monotonic()
        record = {'request': request, 'request_sha256': key, 'payload': payload, 'status': 'running'}
        write_json(target, record)
        try:
            template = request_json(self.endpoint, '/apply-template', payload, timeout=60)
            tokens = request_json(self.endpoint, '/tokenize', {
                'content': template['prompt'], 'add_special': True, 'parse_special': True}, timeout=60)
            count = len(tokens['tokens'])
            record.update(input_tokens=count, rendered_prompt=template['prompt'])
            if count + budget > self.config['max_context_tokens']:
                raise SampleFailure(f'Context overflow: {count}+{budget}>{self.config["max_context_tokens"]}')
            reply = request_json(self.endpoint, '/v1/chat/completions', payload,
                                 timeout=self.config.get('request_timeout', 1800))
            record.update(server_response=reply, response_sha256=digest(reply),
                          output_tokens=reply.get('usage', {}).get('completion_tokens', 0))
            choices = reply.get('choices', [])
            if len(choices) != 1:
                raise SampleFailure('Expected one completion')
            choice = choices[0]
            if choice.get('finish_reason') != 'stop' or reply.get('truncated'):
                raise SampleFailure('Generation truncated or output budget exhausted')
            response = choice['message'].get('content')
            if not isinstance(response, str) or not response.strip():
                raise SampleFailure('Empty generation response')
            if choice['message'].get('tool_calls'):
                raise SampleFailure('Unexpected tool call in fixed Agentless flow')
            reported = reply.get('usage', {}).get('prompt_tokens')
            if reported is not None and reported != count:
                raise RuntimeError(f'Native prompt accounting differs: {count} != {reported}')
            record.update(status='ok', response=response)
            return response
        except SampleFailure as error:
            record.update(status='failed', error_type=type(error).__name__, error=str(error))
            raise
        except Exception as error:
            record.update(status='infrastructure_error', error_type=type(error).__name__, error=str(error))
            raise
        finally:
            record['elapsed_seconds'] = time.monotonic() - started
            write_json(target, record)
