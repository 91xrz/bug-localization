"""Isolated Responses API calls through a user's existing configured provider.

Authentication is read at runtime and never included in saved requests/results.
"""
import json
import os
from pathlib import Path
import time
import tomllib
import urllib.error
import urllib.request
from urllib.parse import urlsplit


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class APITransportError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


def response_text(response):
    parts = []
    for item in response.get('output', []):
        if item.get('type') != 'message' or item.get('role') != 'assistant':
            continue
        for content in item.get('content', []):
            if content.get('type') == 'output_text':
                parts.append(content['text'])
            elif content.get('type') == 'refusal':
                raise ValueError('Model refused the ranking request')
    if not parts and isinstance(response.get('output_text'), str):
        parts.append(response['output_text'])
    return ''.join(parts)


def ranking_payload(prompt, query, candidates, evidence, model, effort='high', max_output_tokens=8192,
                    stream=False, repair=False):
    paths = sorted(candidates)
    if not paths or len(paths) != len(set(paths)) or set(paths) != set(evidence):
        raise ValueError('Invalid candidate/evidence inventory')
    contents = '\n\n'.join('FILE ' + p + '\n' + '\n\n'.join(c['text'] for c in evidence[p]) for p in paths)
    user = 'BUG REPORT:\n' + query + '\n\nCANDIDATE EVIDENCE:\n' + contents
    if repair:
        user += '\nPrevious output repeated or omitted a file. Return each path exactly once: ' + json.dumps(paths)
    schema = {'type': 'object', 'properties': {
        'reasoning': {'type': 'string'},
        'ranked_files': {'type': 'array', 'items': {'type': 'string', 'enum': paths},
                         'minItems': len(paths), 'maxItems': len(paths)}},
        'required': ['reasoning', 'ranked_files'], 'additionalProperties': False}
    return {'model': model, 'instructions': prompt,
            'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': user}]}],
            'reasoning': {'effort': effort}, 'max_output_tokens': max_output_tokens,
            'text': {'format': {'type': 'json_schema', 'name': 'bug_file_ranking', 'strict': True, 'schema': schema}},
            'store': False, 'stream': stream}


def validate_ranking(response, candidates, requested_model):
    model = response.get('model')
    if not isinstance(model, str) or not (model == requested_model or model.startswith(requested_model + '-')):
        raise RuntimeError('Response model identity does not match the requested model')
    if response.get('status') != 'completed':
        raise ValueError('Model response did not complete: ' + str(response.get('status')))
    text = response_text(response)
    if not text.strip():
        raise ValueError('Empty model response')
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError('Model response is not valid JSON') from exc
    if not isinstance(value, dict) or set(value) != {'reasoning', 'ranked_files'} or not isinstance(value['reasoning'], str):
        raise ValueError('Model response does not match the ranking schema')
    order = value['ranked_files']
    if not isinstance(order, list) or not all(isinstance(p, str) for p in order):
        raise ValueError('Ranking must contain file paths')
    if len(order) != len(candidates) or len(set(order)) != len(order) or set(order) != set(candidates):
        raise ValueError('Ranking did not return an exact candidate permutation')
    return order, value['reasoning']


class ConfiguredResponsesClient:
    def __init__(self, config_path='/home/xrz/.codex/config.toml', provider=None):
        config = tomllib.loads(Path(config_path).read_text())
        name = provider or config['model_provider']
        settings = config['model_providers'][name]
        endpoint = settings['base_url'].rstrip('/')
        parsed = urlsplit(endpoint)
        if parsed.scheme != 'https' or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
            raise ValueError('Require an HTTPS provider URL without embedded credentials')
        if settings.get('wire_api') != 'responses':
            raise ValueError('Configured provider does not use Responses API')
        headers = {str(k): str(v) for k, v in settings.get('http_headers', {}).items()}
        token = settings.get('experimental_bearer_token')
        if not token and settings.get('env_key'):
            token = os.environ.get(settings['env_key'])
        if not token:
            raise ValueError('Configured provider has no available API credential')
        headers['Authorization'] = 'Bearer ' + token
        headers['Content-Type'] = 'application/json'
        self._headers = headers
        self._secrets = [token] + [str(v) for v in settings.get('http_headers', {}).values() if len(str(v)) >= 6]
        self.endpoint = endpoint
        self.identity = {'provider_name': name, 'base_url': endpoint, 'wire_api': 'responses',
                         'configured_model': config.get('model'),
                         'configured_client_reasoning_effort': config.get('model_reasoning_effort'),
                         'auth_source': 'existing user provider configuration; credentials omitted',
                         'is_openai_direct': parsed.hostname == 'api.openai.com'}

    def redact(self, value):
        text = str(value)
        for secret in sorted(self._secrets, key=len, reverse=True):
            text = text.replace(secret, '[REDACTED]')
        return text

    def complete(self, payload, timeout=600):
        """Return a terminal response and safe transport metadata; no auto-retries."""
        request = urllib.request.Request(self.endpoint + '/responses',
            data=json.dumps(payload, ensure_ascii=False).encode(), headers=self._headers, method='POST')
        opener = urllib.request.build_opener(NoRedirect())
        started = time.monotonic()
        try:
            with opener.open(request, timeout=timeout) as reply:
                headers = {k: reply.headers[k] for k in ('x-request-id', 'request-id', 'openai-processing-ms') if reply.headers.get(k)}
                content_type = reply.headers.get('Content-Type', '')
                if 'text/event-stream' in content_type:
                    response = None
                    event_types = []
                    for line in reply:
                        line = line.decode('utf-8').strip()
                        if not line.startswith('data:'):
                            continue
                        data = line[5:].strip()
                        if not data or data == '[DONE]':
                            continue
                        event = json.loads(data)
                        kind = event.get('type')
                        event_types.append(kind)
                        if kind in ('response.completed', 'response.incomplete', 'response.failed'):
                            response = event['response']
                        elif kind == 'error':
                            raise APITransportError(self.redact(json.dumps(event, ensure_ascii=False))[:2000])
                    if response is None:
                        raise APITransportError('Stream ended without a terminal response')
                    meta = {'http_status': reply.status, 'headers': headers, 'event_types': sorted(set(event_types)),
                            'streamed': True}
                else:
                    response = json.load(reply)
                    meta = {'http_status': reply.status, 'headers': headers, 'streamed': False}
                # Apply exact-secret redaction even if an upstream service echoes one.
                response = json.loads(self.redact(json.dumps(response, ensure_ascii=False)))
                meta['elapsed_seconds'] = time.monotonic() - started
                return response, meta
        except urllib.error.HTTPError as error:
            body = self.redact(error.read().decode('utf-8', errors='replace'))[:2000]
            raise APITransportError(f'Provider HTTP {error.code}: {body}', error.code) from None
        except APITransportError:
            raise
        except Exception as error:
            raise APITransportError(type(error).__name__ + ': ' + self.redact(error)) from None
