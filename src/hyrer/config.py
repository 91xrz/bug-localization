"""Small configuration and artifact helpers for the four public entry points."""
import gzip
import json
from pathlib import Path

from .paths import ROOT


def load_config(path):
    import yaml
    with Path(path).open(encoding='utf-8') as stream:
        value = yaml.safe_load(stream)
    if not isinstance(value, dict):
        raise ValueError('Expected a configuration mapping')
    return value


def read_json(path):
    path = Path(path)
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == '.gz' else raw)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def resolve(path):
    return (ROOT / path).resolve()
