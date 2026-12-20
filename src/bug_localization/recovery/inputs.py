"""Read the original report and pre-fix candidates, independently of ranking labels."""
from functools import lru_cache
import json
from pathlib import Path

from .common import ROOT, check_query, read, require, sha256_file


@lru_cache(maxsize=1)
def swe_inputs():
    return [json.loads(line) for line in
            (ROOT / 'datasets/locagent_full_swe/records.jsonl').read_text().splitlines()]


def original_query(row, java, query=None):
    raw = query if java else swe_inputs()[row['dataset_row']]['problem_statement']
    check_query(row, raw)
    require(query is None or query == raw.strip(), 'Query differs from the body-only report')
    return raw.strip()


def snapshot(row, java):
    base = ROOT / ('datasets/GHRB_sources' if java else 'repos') / row['repository'] / row['before_fix_sha']
    manifest = read(base / 'snapshot.json')
    require(manifest['repository'] == row['repository'] and manifest['commit'] == row['before_fix_sha'],
            'Snapshot mismatch')
    return base / 'source', manifest


def validate_paths(row, java, items):
    base, manifest = snapshot(row, java)
    paths = [item['file_path'] for item in items]
    require(paths and sorted(set(paths)) == paths, 'Expected a sorted, unique candidate set')
    for name, item in zip(paths, items, strict=True):
        require(not Path(name).is_absolute() and '..' not in Path(name).parts and
                name.endswith('.java' if java else '.py') and manifest['files'][name] == item['sha256'],
                f'Candidate differs from the snapshot: {name}')
    return paths


def source_document(source, item, java):
    path = source / item['file_path']
    require(not path.is_symlink() and sha256_file(path) == item['sha256'], 'Source file changed')
    data = path.read_bytes()
    content = data.decode('utf-8', 'replace') if java else data.decode('utf-8-sig')
    return dict(item, content=content)
