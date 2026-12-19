"""Local safetensors discovery and narrowly scoped encoder cache compatibility."""

import json
from pathlib import Path

from hyrer.data.snapshot import sha256_file


def encoder_implementation_sha256(path):
    return sha256_file(path)


def required_model_files(root):
    root = Path(root).resolve()
    single = root / 'model.safetensors'
    if single.is_file():
        weights = ['model.safetensors']
    else:
        index_name = 'model.safetensors.index.json'
        index = json.loads((root / index_name).read_text(encoding='utf-8'))
        mapping = index.get('weight_map')
        if not isinstance(mapping, dict) or not mapping:
            raise ValueError('Safetensors index needs a non-empty weight_map')
        for tensor, name in mapping.items():
            if (not isinstance(tensor, str) or not tensor or not isinstance(name, str)
                    or not name.endswith('.safetensors') or '/' in name or '\\' in name
                    or ':' in name or name in ('.', '..')):
                raise ValueError('Unsafe or invalid safetensors shard name')
        weights = [index_name, *sorted(set(mapping.values()))]
    required = [*weights, 'config.json', 'tokenizer.json', 'tokenizer_config.json']
    for name in required:
        path = root / name
        if not path.resolve().is_relative_to(root):
            raise ValueError('Model file escapes the local model directory')
        if not path.is_file():
            raise FileNotFoundError('Missing local model file: ' + str(path))
    return required
