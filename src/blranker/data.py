"""Runtime SWE-bench preparation and pinned source snapshot downloads."""
from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
from urllib.request import Request, urlopen
import zipfile

from .config import write_json

DATASET_ID = 'Partha117/swe_bench_formatted'
DATASET_SPLIT = 'test'
DEFAULT_SPLIT_COUNTS = {'train': 600, 'validation': 400, 'test': 1294}


def sha256_file(path):
    with Path(path).open('rb') as handle:
        return hashlib.file_digest(handle, 'sha256').hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def snapshot_inventory(root):
    root = Path(root)
    return {path.relative_to(root).as_posix(): sha256_file(path)
            for path in sorted(root.rglob('*')) if path.is_file()}


def get_snapshot(project, repository, commit):
    """Download one immutable GitHub source snapshot into the runtime directory."""
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('Expected a GitHub owner/repository name')
    if not re.fullmatch(r'[0-9a-f]{40}', str(commit)):
        raise ValueError('Expected a full before-fix commit SHA')
    owner, name = repository.split('/')
    base = Path(project) / 'repos' / owner / name / commit
    source = base / 'source'
    manifest_path = base / 'snapshot.json'
    url = f'https://codeload.github.com/{repository}/zip/{commit}'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('repository') != repository or manifest.get('commit') != commit:
            raise ValueError('Snapshot identity mismatch')
        if snapshot_inventory(source) != manifest.get('files'):
            raise ValueError('Cached source files changed')
        return source, manifest
    if source.exists():
        raise ValueError(f'Incomplete snapshot exists at {base}')
    base.mkdir(parents=True, exist_ok=True)
    archive = base / 'snapshot.zip'
    temporary = base / 'snapshot.zip.part'
    if not archive.exists():
        request = Request(url, headers={'User-Agent': 'blranker-public'})
        downloaded = 0
        with urlopen(request, timeout=60) as response, temporary.open('wb') as handle:
            while chunk := response.read(256 * 1024):
                downloaded += len(chunk)
                if downloaded > 100_000_000:
                    raise ValueError('Snapshot exceeds the 100 MB download limit')
                handle.write(chunk)
        temporary.rename(archive)
    with zipfile.ZipFile(archive) as handle:
        members = handle.infolist()
        if sum(info.file_size for info in members) > 500_000_000:
            raise ValueError('Uncompressed snapshot exceeds the 500 MB limit')
        roots = {PurePosixPath(info.filename).parts[0] for info in members}
        if roots != {name + '-' + commit}:
            raise ValueError('Archive root does not match the requested revision')
        destinations = []
        for info in members:
            parts = PurePosixPath(info.filename).parts[1:]
            if '\\' in info.filename or any(p in ('.', '..') or ':' in p for p in parts):
                raise ValueError('Unsafe archive path')
            destination = source.joinpath(*parts).resolve()
            if not destination.is_relative_to(source.resolve()):
                raise ValueError('Archive path escapes the snapshot directory')
            destinations.append((info, destination))
        source.mkdir()
        for info, destination in destinations:
            if info.is_dir():
                destination.mkdir(parents=True, exist_ok=True)
            else:
                destination.parent.mkdir(parents=True, exist_ok=True)
                destination.write_bytes(handle.read(info))
    manifest = {'repository': repository, 'commit': commit, 'source_url': url,
                'archive_bytes': archive.stat().st_size,
                'archive_sha256': sha256_file(archive),
                'files': snapshot_inventory(source)}
    write_json(manifest_path, manifest)
    return source, manifest


def _parse_files(value):
    if isinstance(value, list):
        values = value
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            values = []
        else:
            try:
                values = json.loads(text)
            except json.JSONDecodeError:
                try:
                    values = ast.literal_eval(text)
                except (SyntaxError, ValueError):
                    values = [line.strip() for line in text.splitlines() if line.strip()]
    else:
        values = []
    if not isinstance(values, list) or any(not isinstance(item, str) or not item.strip() for item in values):
        raise ValueError('Expected a list of changed file paths')
    result = []
    for item in values:
        path = item.replace('\\', '/').lstrip('./')
        if path and path not in result:
            result.append(path)
    return result


def _files_from_patch(patch):
    if not isinstance(patch, str):
        return []
    paths = []
    for line in patch.splitlines():
        if line.startswith('diff --git a/'):
            parts = line.split()
            if len(parts) >= 4:
                path = parts[3][2:]
                if path not in paths:
                    paths.append(path)
    return paths


def _problem_body(row):
    if isinstance(row.get('body'), str) and row['body'].strip():
        return row['body']
    value = row.get('problem_statement')
    if isinstance(value, str) and value.strip():
        return value
    raise ValueError('Dataset row has no nonempty issue body')


def _normalise_row(row, dataset_row):
    repository = row.get('repo_name') or row.get('repo')
    commit = row.get('before_fix_sha') or row.get('base_commit')
    issue_id = row.get('issue_id')
    if issue_id is None:
        instance_id = row.get('instance_id')
        issue_id = instance_id if instance_id is not None else dataset_row
    if not isinstance(repository, str) or not repository or not isinstance(commit, str):
        raise ValueError(f'Invalid repository identity at row {dataset_row}')
    body = _problem_body(row)
    labels = _parse_files(row.get('updated_files'))
    if not labels:
        labels = _files_from_patch(row.get('patch'))
    if not labels:
        raise ValueError(f'No changed-file labels at row {dataset_row}')
    identity = {'dataset_row': dataset_row, 'repository': repository, 'issue_id': issue_id,
                'before_fix_sha': commit, 'query': body, 'gold': labels}
    identity['query_sha256'] = hashlib.sha256(body.encode()).hexdigest()
    identity['labels_sha256'] = digest(labels)
    return identity


def _stable_key(row, seed):
    value = f'{seed}\n{row["repository"]}\n{row["issue_id"]}\n{row["before_fix_sha"]}'
    return hashlib.sha256(value.encode()).digest()


def _quotas(groups, total):
    whole = sum(groups.values())
    if total < 0 or total > whole:
        raise ValueError('Invalid split quota')
    raw = {key: groups[key] * total / whole for key in groups}
    result = {key: int(value) for key, value in raw.items()}
    remaining = total - sum(result.values())
    order = sorted(groups, key=lambda key: (-(raw[key] - result[key]), key))
    for key in order[:remaining]:
        result[key] += 1
    return result


def split_rows(rows, seed, counts=None):
    counts = dict(DEFAULT_SPLIT_COUNTS if counts is None else counts)
    if set(counts) != {'train', 'validation', 'test'}:
        raise ValueError('Split counts must contain train, validation and test')
    if sum(counts.values()) != len(rows):
        raise ValueError(f'Split counts sum to {sum(counts.values())}, dataset has {len(rows)} rows')
    groups = {}
    for row in rows:
        groups.setdefault(row['repository'], []).append(row)
    for values in groups.values():
        values.sort(key=lambda row: _stable_key(row, seed))
    train_quota = _quotas({key: len(value) for key, value in groups.items()}, counts['train'])
    remaining_groups = {key: len(value) - train_quota[key] for key, value in groups.items()}
    validation_quota = _quotas(remaining_groups, counts['validation'])
    output = {name: [] for name in ('train', 'validation', 'test')}
    for key, values in groups.items():
        cut = train_quota[key]
        end = cut + validation_quota[key]
        output['train'].extend(values[:cut])
        output['validation'].extend(values[cut:end])
        output['test'].extend(values[end:])
    for name in output:
        output[name].sort(key=lambda row: row['dataset_row'])
        for position, row in enumerate(output[name], 1):
            row['position'] = position
    return output


def prepare_manifest(runtime_root, dataset_id=DATASET_ID, dataset_split=DATASET_SPLIT,
                     split_seed=20261203, split_counts=None):
    from datasets import load_dataset

    dataset = load_dataset(dataset_id, split=dataset_split)
    rows = [_normalise_row(dict(row), index) for index, row in enumerate(dataset)]
    if len({(row['repository'], row['issue_id']) for row in rows}) != len(rows):
        raise ValueError('Dataset contains duplicate repository and issue identities')
    splits = split_rows(rows, split_seed, split_counts)
    manifest = {'dataset_id': dataset_id, 'dataset_split': dataset_split,
                'split_seed': split_seed,
                'split_counts': {key: len(value) for key, value in splits.items()},
                'samples': {key: value for key, value in splits.items()}}
    path = Path(runtime_root) / 'manifest.json'
    write_json(path, manifest)
    return path, manifest


def load_manifest(runtime_root):
    path = Path(runtime_root) / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'Missing runtime manifest {path}. Run prepare first.')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest.get('samples'), dict):
        raise ValueError('Invalid runtime manifest')
    return manifest
