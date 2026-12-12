"""Resumable GHRB evaluation using the unchanged historical RRL agent.

The full shared selection is validated independently of vector's 5000-row cap.
Immutable Java workspaces/indexes are shared by buggy commit; report/model traces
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
from .bm25 import prepare_report, ranking_metrics
from .ghrb_inputs import collect_files, get_snapshot
from .snapshot import sha256_file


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


MODEL_FAILURE_MESSAGES = frozenset({
    'Local RRL model returned an empty response',
    'RRL live query reformulation did not return a nonempty JSON object',
    'RRL did not produce a valid nonempty candidate-file ranking',
    'RRL agent skipped query reformulation or retrieval; flow is incomplete',
    'RRL model calls failed or exhausted output tokens; inspect the saved calls',
})


def is_model_failure(error, attempt):
    if not isinstance(error, rrl.BudgetExceeded) and (type(error) is not ValueError or str(error) not in MODEL_FAILURE_MESSAGES):
        return False
    # A failed transport/response decoding call must not become a sample zero
    # just because the author agent later rejected its incomplete workflow.
    for path in attempt.glob('call_*.json'):
        call = read(path)
        if call.get('status') == 'failed' and call.get('error') != 'Local RRL model returned an empty response':
            return False
    return True


def guarded_search(search, *args, **kwargs):
    try:
        return search(*args, **kwargs)
    except Exception as error:
        if type(error) is ValueError and str(error) in {
                'RRL BM25 query must be nonempty text', 'RRL BM25 top_k must be in [1, 30]'}:
            raise  # Invalid model tool arguments remain available for author repair.
        raise InfrastructureError('RRL Lucene search failed: ' + str(error)) from error


def select_full(project, config, base):
    from datasets import load_from_disk

    data = load_from_disk(str(project / 'datasets' / base['dataset']))[base['split']]
    frozen = read(project / config['selection_manifest'])
    metadata = project / 'datasets' / base['dataset'] / base['split'] / 'dataset_info.json'
    if frozen['dataset_metadata_sha256'] != sha256_file(metadata):
        raise ValueError('GHRB dataset metadata changed')
    expected = config['expected_samples']
    if len(data) != expected or len(frozen['samples']) != expected:
        raise ValueError('RRL requires the entire frozen GHRB split')
    selected, manifest, seen = [], [], set()
    for position, row in enumerate(data, 1):
        key = (row['repo_name'], row['issue_id'])
        if key in seen:
            raise ValueError('Duplicate repository/issue in GHRB')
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
        raise ValueError('GHRB full selection, report text or gold labels changed')
    return selected, frozen


def verify_protocol(project, config, base):
    """Pin the model, agent and budgets to the completed historical run."""
    rrl.validate_config(config, base)
    if (base['dataset'], base['split'], base.get('source_provider'), base['extensions'], base['query_fields']) != (
            'ghrb_formatted', 'test', None, ['.java'], ['body']):
        raise ValueError('Expected the shared GHRB Java/body-only unpatched buggy-commit protocol')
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
        'rrl.py', 'rrl_index.py', 'rrl_ghrb.py', 'bm25.py', 'batch.py', 'snapshot.py', 'ghrb_inputs.py')}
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
        for name, checksum in completion.get('attempt_files_sha256', {}).items():
            artifact = (marker.parent / name).resolve()
            if not artifact.is_relative_to(marker.parent.resolve()) or sha256_file(artifact) != checksum:
                raise ValueError('RRL completed attempt artifact checksum changed')
        payload = read(payload_path)
        if any(payload.get(key) != value for key, value in identity.items()):
            raise ValueError('RRL payload sample identity changed')
        if record['status'] == 'ok':
            gold = prepare_report(expected[position]['report'], {
                'repository': identity['repository'], 'issue_id': identity['issue_id'],
                'query_fields': ['body']})[1]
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
               'payload_sha256': sha256_file(payload_path),
               'attempt_files_sha256': {p.relative_to(case).as_posix(): sha256_file(p)
                   for p in sorted(payload_path.parent.rglob('*')) if p.is_file() and not p.name.endswith('.tmp')}})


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
                    source_provider=base.get('source_provider'), source_dataset=base['dataset'])
                documents, skipped = collect_files(source, snapshot, base)
                workspace, index, workspace_identity = prepare_workspace(project, folder, source, snapshot, documents)
                candidates = {document['file_path'] for document in documents}
                inputs = {**entry, 'query': query, 'gold_files': gold, 'query_fields': base['query_fields'],
                          'workspace': str(workspace), 'candidate_fingerprint': digest(workspace_identity['candidates']),
                          'candidates': workspace_identity['candidates'], 'skipped_files': skipped,
                          'source_provenance': snapshot.get('source_provenance', snapshot.get('ghrb_source')),
                          'auxiliary_readme_sha256': workspace_identity['readme_sha256']}
                write_json(attempt / 'inputs.json', inputs)
                record = dict(entry)
                try:
                    from . import rrl_index
                    original_search = rrl_index.search_index
                    original_context = author.RunContext
                    def ghrb_context(**kwargs):
                        return original_context(**{**kwargs, 'dataset': 'ghrb'})
                    with (attempt / 'author.stdout.log').open('w') as log, redirect_stdout(log), redirect_stderr(log), \
                            patch.object(rrl, 'LocalChat', GuardedLocalChat), patch.object(author, 'RunContext', ghrb_context), \
                            patch.object(rrl_index, 'search_index', lambda *a, **kw: guarded_search(original_search, *a, **kw)):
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
                    if not is_model_failure(error, attempt):
                        write_json(attempt / 'infrastructure_error.json', {**entry, 'state': 'pending',
                                   'error_type': type(error).__name__, 'error': str(error),
                                   'traceback': traceback.format_exc()})
                        raise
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
