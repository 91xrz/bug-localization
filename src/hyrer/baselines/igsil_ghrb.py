"""GHRB-only IGSIL Java file-level adapter; frozen SWE/Bench4BL code stays unchanged.

Copied from the verified Java adapter with only the data/query/source protocol
changed. Local GHRB snapshots and UTF-8 replacement match the earlier GHRB run.
"""
from hyrer.paths import module_file
from contextlib import contextmanager
import fcntl
import hashlib
import importlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
import types
import urllib.request
import urllib.error
from urllib.parse import urlparse

from hyrer.data.batch import aggregate_results, write_checkpoints, write_json
from hyrer.retrieval.bm25 import prepare_report, ranking_metrics, validate_config
from hyrer.data.ghrb_inputs import collect_files, get_snapshot
from hyrer.retrieval.embeddings import digest
from hyrer.baselines.igsil import LocalDecoder, REVISION
from hyrer.retrieval.languages import parser_for_language
from hyrer.data.snapshot import sha256_file


ADAPTER_VERSION = 'igsil-file-java-ghrb-v1'
PROMPTS = ('file_summary', 'format_correct_prompt', 'file_reflection_prompt')


class MethodFailure(ValueError):
    """A completed localization attempt with a known model-behavior failure."""


class JavaDecoder(LocalDecoder):
    def codegen(self, message, num_samples=1, **kwargs):
        try:
            return super().codegen(message, num_samples=num_samples, **kwargs)
        except urllib.error.HTTPError as error:
            body = error.read(32768).decode('utf-8', errors='replace')
            write_json(self.folder / f'http_error_{self.calls:03d}.json',
                       {'status': error.code, 'response_body': body})
            lowered = body.lower()
            explicit_overflow = any(phrase in lowered for phrase in (
                'context_length_exceeded', 'exceeds the available context',
                'exceeds the context', 'exceed context', 'context size is exceeded',
                'context window is exceeded', 'too long for the context',
            )) or ('exceed' in lowered and ('context length' in lowered or 'context window' in lowered))
            if error.code == 400 and explicit_overflow:
                raise MethodFailure('Model rejected the prompt because it exceeds its context') from error
            raise
        except ValueError as error:
            if str(error) == 'IGSIL prompt exceeds local context; no silent truncation':
                raise MethodFailure(str(error)) from error
            if str(error) == 'IGSIL model output did not finish normally':
                audit = json.loads((self.folder / f'call_{self.calls:03d}.json').read_text())
                if audit.get('response', {}).get('choices', [{}])[0].get('finish_reason') == 'length':
                    raise MethodFailure('IGSIL model output exceeded the output token limit') from error
            # Connection failures, malformed service responses and unexpected
            # implementation errors are not experimental model failures.
            raise


def java_structure(documents):
    """File-level IGSIL consumes file paths and imports, never methods/classes."""
    structure, imports = {}, {}
    parser = parser_for_language('java')
    for document in documents:
        path, content = document['file_path'], document['content']
        if not path.lower().endswith('.java'):
            raise ValueError('The Java adapter received a non-Java candidate')
        current = structure
        parts = path.split('/')
        for part in parts[:-1]:
            current = current.setdefault(part, {})
        current[parts[-1]] = {'classes': [], 'functions': [], 'text': content.splitlines()}
        encoded = content.encode('utf-8')
        tree = parser.parse(encoded)
        # Java imports may be indented, static or span multiple lines. Keep the
        # original declaration text; comments and string literals are not edges.
        imports[path] = [encoded[node.start_byte:node.end_byte].decode('utf-8')
                         for node in tree.root_node.children if node.type == 'import_declaration']
    return structure, imports


def show_java_structure(structure, spacing=0):
    lines = []
    for name, value in structure.items():
        leaf = set(value) == {'classes', 'functions', 'text'}
        lines.append(' ' * spacing + name + ('' if leaf else '/') + '\n')
        if not leaf:
            lines.append(show_java_structure(value, spacing + 4))
    return ''.join(lines)


def parse_java_top5(content):
    if content.count('```') % 2:
        return []
    blocks = re.findall(r'```(?:.*?\n)?(.*?)```', content, re.DOTALL)
    if not blocks:
        return []
    return [line.strip() for line in '\n'.join(blocks).strip().split('\n')
            if line.strip().lower().endswith('.java')]


def java_prompt(text):
    return (text.replace('sklearn/linear_model/__init__.py', 'src/main/java/example/Example.java')
            .replace('sklearn/base.py', 'src/main/java/example/Other.java').replace('.py', '.java'))


def load_author(project, config):
    checkout = (project / config['author_checkout']).resolve()
    if subprocess.check_output(['git', '-C', str(checkout), 'rev-parse', 'HEAD'], text=True).strip() != REVISION:
        raise ValueError('Unexpected IGSIL author revision')
    subprocess.run(['git', '-C', str(checkout), 'diff', '--exit-code', 'HEAD', '--',
                    'CoSIL', 'get_repo_structure'], check=True, stdout=subprocess.DEVNULL)
    sys.path[:0] = [str(checkout), str(checkout / 'CoSIL/fl')]
    package = types.ModuleType('CoSIL')
    package.__path__ = [str(checkout / 'CoSIL')]
    sys.modules['CoSIL'] = package
    author = importlib.import_module('CoSIL.fl.CoSIL')
    return author, importlib.import_module('CoSIL.util.preprocess_data')


def java_localizer(author, imports):
    # Copy function globals so the imported author module itself is unchanged.
    original = author.CoSIL.file_localize_with_g
    namespace = dict(original.__globals__)
    namespace.update(show_project_structure=show_java_structure,
                     get_imports_of_file=lambda path, instance: imports.get(path, []))
    namespace.update({name: java_prompt(namespace[name]) for name in PROMPTS})
    adapted = types.FunctionType(original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__)

    class JavaCoSIL(author.CoSIL):
        file_localize_with_g = adapted

        def _parse_top5_file(self, content):
            return parse_java_top5(content)

    return JavaCoSIL


@contextmanager
def model_factory(factory):
    key = 'CoSIL.util.model'
    sentinel = object()
    previous = sys.modules.get(key, sentinel)
    sys.modules[key] = types.SimpleNamespace(make_model=factory)
    try:
        yield
    finally:
        if previous is sentinel:
            sys.modules.pop(key, None)
        else:
            sys.modules[key] = previous


def load_selection(project, config, base, *, allow_smoke=False):
    """Verify the common manifest independently, without the SWE 5000 cap."""
    from datasets import load_from_disk
    data = load_from_disk(str(project / 'datasets' / base['dataset']))[base['split']]
    selection = json.loads((project / config['selection_manifest']).read_text())
    metadata = project / 'datasets' / base['dataset'] / base['split'] / 'dataset_info.json'
    if sha256_file(metadata) != selection['dataset_metadata_sha256']:
        raise ValueError('Dataset metadata changed')
    if len(data) != config['expected_reports']:
        raise ValueError('Unexpected GHRB corpus size')
    if allow_smoke:
        if not 1 <= len(selection['samples']) <= 50:
            raise ValueError('Explicit smoke selections must contain 1-50 reports')
    elif len(selection['samples']) != len(data):
        raise ValueError('Require the complete GHRB selection')
    samples, seen = [], set()
    for position, entry in enumerate(selection['samples'], 1):
        index = entry['dataset_row']
        if not allow_smoke and index != position - 1:
            raise ValueError('Full selection must preserve original dataset row order')
        if type(index) is not int or not 0 <= index < len(data):
            raise ValueError('Invalid selected dataset row')
        row = data[index]
        key = row['repo_name'], row['issue_id']
        if key in seen:
            raise ValueError('Duplicate GHRB report')
        seen.add(key)
        expected = {'position': position, 'dataset_row': index, 'repository': row['repo_name'],
                    'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha'],
                    'query_sha256': hashlib.sha256(json.dumps({field: row.get(field) for field in base['query_fields']}, sort_keys=True).encode()).hexdigest(),
                    'labels_sha256': hashlib.sha256(str(row.get('updated_files')).encode()).hexdigest()}
        if expected != entry:
            raise ValueError('Report/query/labels differ from the common selection')
        samples.append({'dataset_row': index, 'report': row})
    if digest(selection['samples']) != selection['selection_sha256']:
        raise ValueError('Invalid selection checksum')
    return samples, selection


def validate_service(project, config):
    endpoint = config['endpoint']
    if urlparse(endpoint).hostname not in ('127.0.0.1', 'localhost', '::1'):
        raise ValueError('Only a local model service is allowed')
    reference = json.loads((project / config['reference_run'] / 'provenance.json').read_text())
    model = (project / config['model_file']).resolve()
    if sha256_file(model) != reference['model_sha256']:
        raise ValueError('Model differs from the previous SWE IGSIL run')
    model_manifest = json.loads((model.parent / 'manifest.json').read_text())
    for name in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        if sha256_file(project / config['tokenizer_path'] / name) != model_manifest['source_files_sha256'][name]:
            raise ValueError('Tokenizer differs from the original model checkpoint: ' + name)
    with urllib.request.urlopen(endpoint.removesuffix('/v1') + '/props', timeout=5) as response:
        props = json.load(response)
    if Path(props['model_path']).resolve() != model:
        raise ValueError('Wrong model served')
    if config['model'] != props['model_alias']:
        raise ValueError('Configured model alias differs from the local service')
    for key in ('default_generation_settings', 'total_slots', 'model_alias', 'model_ftype', 'build_info'):
        if props.get(key) != reference['server_properties'].get(key):
            raise ValueError('IGSIL service differs from the previous run: ' + key)
    return props, reference['model_sha256']


def summarize(folder, records, count, context):
    summary = {**context, **aggregate_results(records, 10, count)}
    if summary['pending_samples']:
        summary['metrics_at_5'] = None
    else:
        names = ('average_precision_at_k', 'reciprocal_rank_at_k', 'top_1', 'top_5', 'recall_at_k')
        summary['metrics_at_5'] = {name: sum(record['metrics_at_5'][name] for record in records
                                            if record['status'] == 'ok') / count for name in names}
    write_checkpoints(folder, records, summary)
    return summary


def read_completed(case, entry):
    path = case / 'completed.json'
    if not path.exists():
        return None
    complete = json.loads(path.read_text())
    record = complete['record']
    for key in ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha'):
        if record[key] != entry[key]:
            raise ValueError('Saved report identity changed')
    for name, checksum in complete['files_sha256'].items():
        if sha256_file(case / name) != checksum:
            raise ValueError('Saved result/call changed: ' + name)
    return record


def run(project, config, output, *, limit=None, selection_manifest=None):
    """Run against an already-started local server; the parent owns GPU scheduling."""
    from transformers import AutoTokenizer
    project, folder = project.resolve(), (project / output).resolve()
    if selection_manifest is not None:
        config = {**config, 'selection_manifest': str(selection_manifest)}
    base = json.loads((project / config['base_config']).read_text())
    validate_config(base)
    if (base['dataset'], base['split'], base['extensions'], base['query_fields'], base['top_k'], base.get('source_provider')) != (
            'ghrb_formatted', 'test', ['.java'], ['body'], 10, None):
        raise ValueError('Require the frozen GHRB Java/body-with-title/pre-fix/@10 protocol')
    selected, selection = load_selection(project, config, base, allow_smoke=selection_manifest is not None)
    if limit is not None:
        if type(limit) is not int or not 1 <= limit <= len(selected):
            raise ValueError('Invalid smoke limit')
        selected = selected[:limit]
    author, preprocess = load_author(project, config)
    props, model_hash = validate_service(project, config)
    tokenizer = AutoTokenizer.from_pretrained(str(project / config['tokenizer_path']), local_files_only=True)
    files = [Path(__file__), project / config['base_config'], project / 'experiments/baselines/run.py',
             *(module_file(name + '.py') for name in ('igsil', 'bm25', 'snapshot', 'ghrb_inputs', 'batch', 'languages'))]
    tokenizer_files = [path for path in (project / config['tokenizer_path']).iterdir()
                       if path.is_file() and (path.name.startswith('tokenizer') or path.name in ('vocab.json', 'merges.txt', 'special_tokens_map.json'))]
    protocol = {'adapter': ADAPTER_VERSION, 'author_revision': REVISION, 'base': base, 'config': config,
                'selection_sha256': selection['selection_sha256'], 'selected_samples': len(selected),
                'model_sha256': model_hash, 'server_properties': props,
                'implementation_sha256': {str(p.relative_to(project)): sha256_file(p) for p in files},
                'tokenizer_sha256': {p.name: sha256_file(p) for p in tokenizer_files},
                'java_parser_versions': {name: version(name) for name in ('tree-sitter', 'tree-sitter-java')},
                'java_adaptation': ['file tree retains Java and dotted directory names',
                                    'answer parser accepts .java; only example paths/suffixes in three prompts change',
                                    'imports are original Java import declarations parsed with Tree-sitter',
                                    'file-level path/import stage only; no class/function localization'],
                'query': 'body already contains the original title; do not prepend title again',
                'source': 'offline GHRB verified before-fix snapshots; UTF-8 replacement decoding',
                'ranking': 'author ordered Top5; no fabricated tail; report @5 and @10',
                'failure_policy': 'known model-behavior failures count zero; infrastructure/integrity errors stop with the report pending; retain all labels and completed failures on resume'}
    # Server uptime/throughput fields may change, but all decoding properties are checked above.
    frozen_props = {key: props.get(key) for key in ('default_generation_settings', 'total_slots', 'model_alias', 'model_ftype', 'build_info', 'model_path')}
    protocol['server_properties'] = frozen_props
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / 'protocol.json').exists():
            if json.loads((folder / 'protocol.json').read_text()) != protocol:
                raise ValueError('Resume protocol/code/model differs; use a new output directory')
        else:
            if any(path.name != '.run.lock' for path in folder.iterdir()):
                raise ValueError('Nonempty output directory without a frozen protocol')
            write_json(folder / 'protocol.json', protocol)
            write_json(folder / 'selection.json', selection)
        records = []
        context = {'variant': ADAPTER_VERSION, 'selection_sha256': selection['selection_sha256'],
                   'scope': 'full134' if limit is None and selection_manifest is None else 'smoke_' + str(len(selected))}
        for entry in selection['samples'][:len(selected)]:
            record = read_completed(folder / 'cases' / f"{entry['position']:05d}", entry)
            if record:
                records.append(record)
        summary = summarize(folder, records, len(selected), context)
        done = {record['position'] for record in records}
        original_cwd = Path.cwd()
        work = folder / 'work'
        (work / 'repo_structures').mkdir(parents=True, exist_ok=True)
        os.chdir(work)
        try:
            for pos, sample in enumerate(selected, 1):
                if pos in done:
                    continue
                row = sample['report']
                case = folder / 'cases' / f'{pos:05d}'
                case.mkdir(parents=True, exist_ok=True)
                # Interrupted attempts remain immutable; their calls are never overwritten.
                number = max([int(p.name.split('_')[-1]) for p in case.glob('attempt_*') if p.is_dir()] or [0]) + 1
                attempt = case / f'attempt_{number:03d}'
                attempt.mkdir()
                record = {key: selection['samples'][pos - 1][key] for key in
                          ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')}
                started = time.monotonic()
                write_json(attempt / 'input.json', {'selection_entry': selection['samples'][pos - 1],
                                                   'state': 'pending', 'attempt': number})
                print(f'[{pos}/{len(selected)}] IGSIL Java {row["repo_name"]} #{row["issue_id"]}', flush=True)
                # Source, labels, candidates and structure integrity are outside
                # the recoverable model-behavior block. Any error stops the run.
                _, gold, query = prepare_report(row, {**base, 'repository': row['repo_name'], 'issue_id': row['issue_id']})
                source, snapshot = get_snapshot(project, row['repo_name'], row['before_fix_sha'],
                                                source_dataset=base['dataset'])
                documents, skipped = collect_files(source, snapshot, base)
                structure, imports = java_structure(documents)
                expected = {document['file_path'] for document in documents}
                if {item[0] for item in preprocess.extract_structure(structure)[0]} != expected:
                    raise ValueError('Author structure differs from the shared candidate files')
                write_json(attempt / 'input.json', {'selection_entry': selection['samples'][pos - 1],
                           'state': 'prepared', 'attempt': number, 'query': query, 'gold_files': gold,
                           'candidate_files': [{'file_path': d['file_path'], 'sha256': d['sha256']} for d in documents],
                           'missing_gold': sorted(set(gold) - expected),
                           'source_provenance': snapshot['source_provenance']})
                instance = f'case_{pos}'
                write_json(work / 'repo_structures' / (instance + '.json'), {'structure': structure})
                holder = []

                def make_model(model, logger, max_tokens=None, temperature=0, **kwargs):
                    decoder = JavaDecoder(endpoint=config['endpoint'], alias=config['model'], tokenizer=tokenizer,
                                          folder=attempt, temperature=temperature, max_tokens=max_tokens)
                    holder.append(decoder)
                    return decoder

                logger = logging.getLogger('igsil-java-' + str(pos))
                logger.setLevel(logging.INFO)
                logger.propagate = False
                handler = logging.FileHandler(attempt / 'author.log', encoding='utf-8')
                logger.addHandler(handler)
                try:
                    with model_factory(make_model):
                        ranking, artifact, trajectory = java_localizer(author, imports)(
                            instance, structure, query, config['model'], logger).file_localize_with_g()
                    if not isinstance(ranking, list) or not ranking or any(path not in expected for path in ranking):
                        raise MethodFailure('IGSIL returned no nonempty valid file ranking')
                    ranking = list(dict.fromkeys(ranking))
                    if len(ranking) > 5:
                        raise MethodFailure('IGSIL output exceeded the frozen Top5 limit')
                except MethodFailure as error:
                    record.update(status='failed', error_type=type(error).__name__, error=str(error))
                    write_json(attempt / 'error.json', {**record, 'traceback': traceback.format_exc()})
                    print('Method failed:', str(error), flush=True)
                finally:
                    handler.close()
                    logger.removeHandler(handler)
                if record.get('status') != 'failed':
                    result = {**record, 'query': query, 'gold_files': gold, 'ranking': ranking,
                              'metrics': ranking_metrics(ranking, gold, 10), 'metrics_at_5': ranking_metrics(ranking, gold, 5),
                              'missing_gold': sorted(set(gold) - expected),
                              'candidate_files': [{'file_path': d['file_path'], 'sha256': d['sha256']} for d in documents],
                              'skipped_files': skipped, 'source_provenance': snapshot['source_provenance'],
                              'snapshot_provenance': {key: value for key, value in snapshot.items() if key != 'files'},
                              'model_calls': sum(decoder.calls for decoder in holder),
                              'author_artifact': artifact, 'author_trajectory': trajectory}
                    write_json(attempt / 'result.json', result)
                    record.update(status='ok', metrics=result['metrics'], metrics_at_5=result['metrics_at_5'],
                                  missing_gold=result['missing_gold'], indexed_files=len(documents),
                                  result_file=(attempt / 'result.json').relative_to(folder).as_posix())
                record['elapsed_seconds'] = time.monotonic() - started
                complete = {'record': record, 'files_sha256': {p.relative_to(case).as_posix(): sha256_file(p)
                            for p in sorted(attempt.iterdir()) if p.is_file()}}
                write_json(case / 'completed.json', complete)
                records.append(record)
                records.sort(key=lambda item: item['position'])
                summary = summarize(folder, records, len(selected), context)
        except BaseException as error:
            if 'attempt' in locals():
                write_json(attempt / 'infrastructure_error.json', {'state': 'pending',
                           'error_type': type(error).__name__, 'error': str(error), 'traceback': traceback.format_exc()})
            raise
        finally:
            os.chdir(original_cwd)
    return folder, summary
