"""Resumable Bench4BL evaluation using the unchanged historical RRL agent.

The full shared selection is validated independently of vector's 5000-row cap.
Immutable Java workspaces/indexes are shared by release; report/model traces
remain private. Atomic completion markers, not logs or partial checkpoints,
determine which reports may be skipped on restart.
"""

from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time
import traceback
import urllib.error
import urllib.request
from unittest.mock import patch
import uuid

from . import rrl
from .batch import aggregate_results, write_checkpoints, write_json
from .blaze import digest
from .bm25 import collect_files, prepare_report, ranking_metrics
from .snapshot import get_snapshot, sha256_file


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def timestamp():
    return datetime.now(timezone.utc).isoformat()


class InfrastructureError(BaseException):
    """Stop author retry loops without treating a dead server as a bad report."""


class GuardedLocalChat(rrl.LocalChat):
    def __call__(self, *args, **kwargs):
        try:
            return super().__call__(*args, **kwargs)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise InfrastructureError(str(error)) from error


def select_full(project, config, base):
    from datasets import load_from_disk

    data = load_from_disk(str(project / 'datasets' / base['dataset']))[base['split']]
    frozen = read(project / config['selection_manifest'])
    metadata = project / 'datasets' / base['dataset'] / base['split'] / 'dataset_info.json'
    if frozen['dataset_metadata_sha256'] != sha256_file(metadata):
        raise ValueError('Bench4BL dataset metadata changed')
    expected = config['expected_samples']
    if len(data) != expected or len(frozen['samples']) != expected:
        raise ValueError('RRL requires the entire frozen Bench4BL split')
    selected, manifest, seen = [], [], set()
    for position, row in enumerate(data, 1):
        key = (row['repo_name'], row['issue_id'])
        if key in seen:
            raise ValueError('Duplicate repository/issue in Bench4BL')
        seen.add(key)
        entry = {'position': position, 'dataset_row': position - 1,
                 'repository': row['repo_name'], 'issue_id': row['issue_id'],
                 'before_fix_sha': row.get('before_fix_sha'),
                 'query_sha256': hashlib.sha256(json.dumps(
                     {field: row.get(field) for field in base['query_fields']}, sort_keys=True).encode()).hexdigest(),
                 'labels_sha256': hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest()}
        manifest.append(entry)
        selected.append({'identity': entry, 'report': row})
    if manifest != frozen['samples'] or digest(manifest) != frozen['selection_sha256']:
        raise ValueError('Bench4BL full selection, report text or gold labels changed')
    return selected, frozen


def verify_protocol(project, config, base):
    """Pin the model, agent and budgets to the completed historical run."""
    rrl.validate_config(config, base)
    if (base['dataset'], base['split'], base.get('source_provider'), base['extensions'], base['query_fields']) != (
            'bench4bl_formatted', 'test', 'bench4bl_release', ['.java'], ['title', 'body']):
        raise ValueError('Expected the shared Bench4BL Java/title+body release-snapshot protocol')
    reference = read(project / config['reference_run'] / 'summary.json')
    previous = read(project / config['reference_run'] / 'effective_config.json')['rrl']
    for field in ('author_checkout', 'dependency_path', 'model', 'model_file', 'tokenizer_path',
                  'context_tokens', 'max_output_tokens', 'max_calls', 'timeout_seconds'):
        if config[field] != previous[field]:
            raise ValueError('Historical RRL setting changed: ' + field)
    model = project / config['model_file']
    model_hash = sha256_file(model)
    preparation = read(model.parent / 'manifest.json')
    if model_hash != reference['model']['sha256'] or model_hash != preparation['gguf_sha256']:
        raise ValueError('RRL GGUF differs from the historical evaluation')
    tokenizer = {name: sha256_file(project / config['tokenizer_path'] / name)
                 for name in ('config.json', 'tokenizer.json', 'tokenizer_config.json')}
    if tokenizer != reference['model']['tokenizer']:
        raise ValueError('RRL tokenizer differs from historical evaluation')
    for name, checksum in reference['implementation_sha256'].items():
        if sha256_file(Path(rrl.__file__).with_name(name)) != checksum:
            raise ValueError('Historical RRL implementation changed: ' + name)
    implementation = {name: sha256_file(Path(__file__).with_name(name)) for name in (
        'rrl.py', 'rrl_index.py', 'rrl_bench4bl.py', 'bm25.py', 'batch.py', 'snapshot.py', 'bench4bl.py')}
    return {'model_sha256': model_hash, 'tokenizer_sha256': tokenizer,
            'implementation_sha256': implementation}, reference


def subset_positions(path, full_selection):
    subset = read(path)
    if subset['dataset_metadata_sha256'] != full_selection['dataset_metadata_sha256']:
        raise ValueError('RRL smoke dataset metadata differs from full selection')
    if digest(subset['samples']) != subset['selection_sha256']:
        raise ValueError('RRL smoke selection checksum changed')
    positions = []
    for position, entry in enumerate(subset['samples'], 1):
        dataset_row = entry['dataset_row']
        if type(dataset_row) is not int or not 0 <= dataset_row < len(full_selection['samples']):
            raise ValueError('RRL smoke row is outside full selection')
        full = full_selection['samples'][dataset_row]
        if entry != {**full, 'position': position}:
            raise ValueError('RRL smoke sample differs from its frozen full-selection identity')
        positions.append(full['position'])
    return positions


def verify_server(project, config, reference):
    with urllib.request.urlopen(config['endpoint'].rstrip('/') + '/models', timeout=5) as response:
        models = json.load(response)
    if config['model'] not in [entry['id'] for entry in models['data']]:
        raise ValueError('RRL model alias is not served')
    root = config['endpoint'].rstrip('/').removesuffix('/v1')
    with urllib.request.urlopen(root + '/props', timeout=5) as response:
        properties = json.load(response)
    if Path(properties.get('model_path', '')).resolve() != (project / config['model_file']).resolve():
        raise ValueError('RRL server serves a different GGUF')
    for field in ('default_generation_settings', 'total_slots', 'model_alias', 'model_ftype', 'build_info'):
        if properties.get(field) != reference['server_properties'].get(field):
            raise ValueError('RRL server settings changed: ' + field)
    return properties


def initialize(folder, identity, selection):
    path = folder / 'run_identity.json'
    if path.exists():
        if read(path) != identity:
            raise ValueError('RRL resume identity changed; preserve this run and use a new output directory')
        if read(folder / 'selection.json') != selection:
            raise ValueError('RRL saved selection changed')
        return
    if any(folder.iterdir()):
        raise ValueError('RRL output has artifacts without a valid run identity')
    write_json(folder / 'selection.json', selection)
    write_json(path, identity)


def recover_records(folder, samples):
    """Validate every terminal marker and payload before skipping any case."""
    expected = {sample['identity']['position']: sample for sample in samples}
    records = []
    for marker in sorted((folder / 'cases').glob('*/completion.json')):
        completion = read(marker)
        record = completion['record']
        position = record['position']
        if position not in expected or marker.parent.name != f'{position:05d}':
            raise ValueError('Unexpected RRL completed sample')
        identity = expected[position]['identity']
        if any(record.get(key) != value for key, value in identity.items()):
            raise ValueError('RRL completed sample identity changed')
        relative = Path(completion['payload_file'])
        payload_path = (folder / relative).resolve()
        if relative.is_absolute() or not payload_path.is_relative_to(marker.parent.resolve()):
            raise ValueError('RRL completion payload escaped its case')
        if sha256_file(payload_path) != completion['payload_sha256']:
            raise ValueError('RRL completed payload checksum changed')
        payload = read(payload_path)
        if any(payload.get(key) != value for key, value in identity.items()):
            raise ValueError('RRL payload sample identity changed')
        if record['status'] == 'ok':
            gold = prepare_report(expected[position]['report'], {
                'repository': identity['repository'], 'issue_id': identity['issue_id'],
                'query_fields': ['title', 'body']})[1]
            metrics = ranking_metrics(payload['ranking'], gold, 10)
            if metrics != record['metrics'] or metrics != payload['metrics']:
                raise ValueError('RRL completed metrics do not match ranking and frozen gold')
            inputs_path = payload_path.with_name('inputs.json')
            if sha256_file(inputs_path) != payload['inputs_sha256']:
                raise ValueError('RRL completed inputs changed')
            candidates = {item['file_path'] for item in read(inputs_path)['candidates']}
            if not payload['ranking'] or not set(payload['ranking']).issubset(candidates):
                raise ValueError('RRL completed ranking escaped shared Java candidates')
        elif record['status'] != 'failed':
            raise ValueError('RRL completion must be successful or failed')
        records.append(record)
    return sorted(records, key=lambda item: item['position'])


def prepare_workspace(project, folder, source, snapshot, documents):
    from .rrl_index import prepare_index

    inventory = [{'file_path': item['file_path'], 'sha256': item['sha256'],
                  'utf8_sha256': hashlib.sha256(item['content'].encode()).hexdigest()} for item in documents]
    readme = source / 'README.md'
    identity = {'repository': snapshot['repository'], 'commit': snapshot['commit'],
                'candidates': inventory, 'readme_sha256': sha256_file(readme) if readme.is_file() else None}
    cache = folder / 'workspaces' / digest(identity)
    if cache.exists():
        if read(cache / 'workspace.json') != identity:
            raise ValueError('RRL cached workspace identity changed')
        for item in inventory:
            if sha256_file(cache / item['file_path']) != item['utf8_sha256']:
                raise ValueError('RRL cached source content changed: ' + item['file_path'])
        if identity['readme_sha256'] and sha256_file(cache / 'README.md') != identity['readme_sha256']:
            raise ValueError('RRL cached README changed')
        return cache, prepare_index(project, cache, documents), identity
    cache.parent.mkdir(parents=True, exist_ok=True)
    build = cache.with_name(cache.name + '.building-' + uuid.uuid4().hex)
    build.mkdir()
    for document in documents:
        target = build / document['file_path']
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(document['content'], encoding='utf-8')
    if readme.is_file():
        shutil.copyfile(readme, build / 'README.md')
    audit = prepare_index(project, build, documents)
    write_json(build / 'workspace.json', identity)
    build.rename(cache)
    return cache, audit, identity


def complete_case(folder, case, record, payload_path):
    write_json(case / 'completion.json', {'record': record,
               'payload_file': payload_path.relative_to(folder).as_posix(),
               'payload_sha256': sha256_file(payload_path)})


def evaluate(project, config, folder, *, positions=None, selection_path=None, max_new_samples=None, preflight=False):
    from .rrl_index import set_runtime

    project, folder = Path(project).resolve(), Path(folder).resolve()
    base = read(project / config['base_config'])
    protocol, reference = verify_protocol(project, config, base)
    samples, selection = select_full(project, config, base)
    if selection_path is not None:
        if positions is not None:
            raise ValueError('Use either --selection or --positions for smoke selection')
        positions = subset_positions(project / selection_path, selection)
    if positions is not None:
        if not positions or len(set(positions)) != len(positions) or any(
                type(p) is not int or not 1 <= p <= len(samples) for p in positions):
            raise ValueError('Smoke positions must be unique positions from the full selection')
        samples = [samples[p - 1] for p in sorted(positions)]
    if max_new_samples is not None and (type(max_new_samples) is not int or max_new_samples < 1):
        raise ValueError('max_new_samples must be positive')
    runtime = set_runtime(project)
    author, author_tools, path_utils, author_identity = rrl.load_author(project, config)
    identity = {'config': config, 'base': base, 'protocol': protocol, 'runtime': runtime,
                'author': author_identity, 'selection_sha256': selection['selection_sha256'],
                'active_positions': [sample['identity']['position'] for sample in samples],
                'scope': 'full' if positions is None else 'smoke', 'full_samples': len(selection['samples'])}
    if preflight:
        return {'status': 'preflight_passed', 'selected_samples': len(samples), 'identity': identity}
    server = verify_server(project, config, reference)
    folder.parent.mkdir(parents=True, exist_ok=True)
    with folder.with_name(folder.name + '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        folder.mkdir(exist_ok=True)
        initialize(folder, identity, selection)
        records = recover_records(folder, samples)
        completed = {record['position'] for record in records}
        context = {'variant': config['runtime_variant'], 'dataset': base['dataset'], 'split': base['split'],
                   'selection_sha256': selection['selection_sha256'], 'full_samples': len(selection['samples']),
                   'scope': identity['scope'], 'server_properties': server}
        def checkpoint(**extra):
            summary = {**context, **aggregate_results(records, 10, len(samples)), 'updated_at': timestamp(), **extra}
            write_checkpoints(folder, records, summary)
            return summary
        summary = checkpoint()
        newly_completed = 0
        try:
            for sample in samples:
                entry, row = sample['identity'], sample['report']
                if entry['position'] in completed:
                    continue
                if max_new_samples is not None and newly_completed >= max_new_samples:
                    break
                case = folder / 'cases' / f"{entry['position']:05d}"
                attempt = case / 'attempts' / uuid.uuid4().hex
                attempt.mkdir(parents=True)
                started = time.monotonic()
                print(f"[{len(records) + 1}/{len(samples)}] RRL {row['repo_name']} #{row['issue_id']}", flush=True)
                # Preparation errors stop the run with this sample still pending.
                _, gold, query = prepare_report(row, {**base, 'repository': row['repo_name'], 'issue_id': row['issue_id']})
                source, snapshot = get_snapshot(project, row['repo_name'], row['before_fix_sha'],
                    source_provider=base['source_provider'], source_dataset=base['dataset'])
                documents, skipped = collect_files(source, snapshot, base)
                workspace, index, workspace_identity = prepare_workspace(project, folder, source, snapshot, documents)
                candidates = {document['file_path'] for document in documents}
                inputs = {**entry, 'query': query, 'query_fields': base['query_fields'],
                          'workspace': str(workspace), 'candidate_fingerprint': digest(workspace_identity['candidates']),
                          'candidates': workspace_identity['candidates'], 'skipped_files': skipped,
                          'source_provenance': snapshot.get('bench4bl_source'),
                          'auxiliary_readme_sha256': workspace_identity['readme_sha256']}
                write_json(attempt / 'inputs.json', inputs)
                record = dict(entry)
                try:
                    original_context = author.RunContext
                    def bench4bl_context(**kwargs):
                        return original_context(**{**kwargs, 'dataset': 'bench4bl'})
                    with (attempt / 'author.stdout.log').open('w') as log, redirect_stdout(log), redirect_stderr(log), \
                            patch.object(rrl, 'LocalChat', GuardedLocalChat), patch.object(author, 'RunContext', bench4bl_context):
                        result = rrl.run_agent(author, author_tools, path_utils,
                            config={**config, '_repository': row['repo_name']}, query=query,
                            repo_dir=workspace, candidates=candidates, folder=attempt)
                    metrics = ranking_metrics(result['ranking'], gold, 10)
                    payload_path = attempt / 'result.json'
                    payload = {**entry, **result, 'metrics': metrics, 'gold_files': gold,
                               'missing_gold': sorted(set(gold) - candidates), 'indexed_files': len(documents),
                               'candidate_fingerprint': inputs['candidate_fingerprint'], 'index': index,
                               'inputs_sha256': sha256_file(attempt / 'inputs.json')}
                    write_json(payload_path, payload)
                    record.update(status='ok', metrics=metrics, missing_gold=payload['missing_gold'],
                                  indexed_files=len(documents), result_file=payload_path.relative_to(folder).as_posix())
                except (Exception, rrl.BudgetExceeded) as error:
                    payload_path = attempt / 'error.json'
                    record.update(status='failed', error_type=type(error).__name__, error=str(error))
                    write_json(payload_path, {**record, 'traceback': traceback.format_exc()})
                record['elapsed_seconds'] = time.monotonic() - started
                complete_case(folder, case, record, payload_path)
                records.append(record)
                records.sort(key=lambda value: value['position'])
                summary = checkpoint()
                newly_completed += 1
        except BaseException as error:
            checkpoint(execution_status='interrupted', interruption_type=type(error).__name__, interruption=str(error))
            raise
        return summary
