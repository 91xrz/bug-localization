"""Immutable experiment paths, atomic JSON artifacts and provenance."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
from time import time
from datetime import datetime, timezone

from hyrer.config import ROOT, load_config, read_json
from hyrer.retrieval.embeddings import digest

CFG = load_config(ROOT / 'configs/blranker.yaml')
EXP = CFG['experiment']
WORK = ROOT / 'artifacts/work'
RUN = ROOT / 'artifacts/single'
SPLITS = ('train', 'validation', 'test', 'ghrb')
SIZES = dict(zip(SPLITS, (600, 400, 1294, 134), strict=True))


def check(condition, reason):
    if not condition:
        raise ValueError(str(reason))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


def revision():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    tmp.write_bytes(data)
    tmp.replace(path)


def save(path, value):
    data = (json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))+'\n').encode()
    atomic(path, gzip.compress(data, compresslevel=2, mtime=0) if path.suffix == '.gz' else data)


def receipt(started, **fields):
    return dict(code=revision(), config_sha256=digest(CFG), started_utc=datetime.fromtimestamp(
        started, timezone.utc).isoformat(), ended_utc=utc(), seconds=time()-started, **fields)


def reports(split):
    rows = read_json(WORK/'inventory'/f'{split}.json.gz')
    check(len(rows) == SIZES[split] and len({r['dataset_row'] for r in rows}) == len(rows), split)
    return rows
