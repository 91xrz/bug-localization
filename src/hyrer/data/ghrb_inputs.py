"""Verified offline GHRB buggy revisions, shared by the external replicas."""
import json
from pathlib import Path
import re

from hyrer.data.snapshot import sha256_file, snapshot_inventory


def get_snapshot(project, repository, commit, *, source_provider=None, source_dataset=None):
    if source_provider is not None or source_dataset not in (None, 'ghrb_formatted'):
        raise ValueError('GHRB requires the acquired buggy-commit source protocol')
    if not re.fullmatch(r'[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+', repository):
        raise ValueError('Invalid GHRB repository')
    if not re.fullmatch(r'[0-9a-f]{40}', commit or ''):
        raise ValueError('A full GHRB buggy commit is required')
    root = Path(project) / 'datasets/GHRB_sources'
    folder = root / repository / commit
    source = folder / 'source'
    path = folder / 'snapshot.json'
    manifest = json.loads(path.read_text())
    aliases = json.loads((root / 'repository_aliases.json').read_text())
    if (manifest['repository'] != repository or manifest['commit'] != commit
            or manifest['canonical_repository'] != aliases[repository]
            or Path(manifest['source']).resolve() != source.resolve()):
        raise ValueError('GHRB source identity changed')
    if any(p.is_symlink() for p in source.rglob('*')):
        raise ValueError('Symlinks are not permitted within a GHRB source snapshot')
    if snapshot_inventory(source) != manifest['files']:
        raise ValueError('GHRB source contents changed')
    if not manifest['files'] or any(not p.endswith('.java') for p in manifest['files']):
        raise ValueError('Unexpected GHRB materialized source inventory')
    result = dict(manifest)
    result['source_provenance'] = {
        'dataset': 'ghrb_formatted', 'repository': repository,
        'canonical_repository': aliases[repository], 'commit': commit,
        'source_revision_role': 'GHRB buggy_commit without test patch',
        'snapshot_manifest_sha256': sha256_file(path),
        'archive_sha256': manifest['archive_sha256'],
        'source_url': manifest['source_url'],
        'decoding': 'utf-8 errors=replace, matching the existing GHRB experiment',
    }
    return source, result


def collect_files(source, manifest, config):
    documents, skipped = [], []
    for relative, checksum in sorted(manifest['files'].items()):
        path = Path(relative)
        if path.suffix.lower() not in config['extensions']:
            skipped.append({'file_path': relative, 'reason': 'extension_not_selected'})
            continue
        if any(part in config['exclude_directories'] for part in path.parts):
            skipped.append({'file_path': relative, 'reason': 'excluded_directory'})
            continue
        raw = (source / path).read_bytes()
        if len(raw) > config['max_file_bytes']:
            skipped.append({'file_path': relative, 'reason': 'too_large'})
            continue
        documents.append({'file_path': relative, 'content': raw.decode('utf-8', errors='replace'),
                          'repo': manifest['repository'], 'commit': manifest['commit'], 'sha256': checksum})
    if not documents:
        raise ValueError('No eligible GHRB source files')
    return documents, skipped
