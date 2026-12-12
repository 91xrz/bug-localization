"""Agentless complete file-level localization on the frozen local SWE cohort."""
from datetime import datetime, timezone, timedelta
import fcntl
from importlib.metadata import version
import json
from pathlib import Path
import time
import traceback

from .agentless_core import (AuthorCode, build_chunks, build_structure, combine_rankings,
                             filter_irrelevant_response, make_messages, parse_file_response)
from .agentless_embedding import AgentlessEmbedding
from .agentless_runtime import LocalGenerator, SampleFailure
from .batch import aggregate_results, write_checkpoints, write_json
from .bm25 import collect_files, prepare_report, ranking_metrics, validate_config
from .embeddings import digest
from .snapshot import get_snapshot, sha256_file
from .vector import select_reports


MODULES = ['agentless.py', 'agentless_core.py', 'agentless_embedding.py',
           'agentless_runtime.py', 'genloc_runtime.py', 'bm25.py', 'batch.py',
           'vector.py', 'snapshot.py', 'embeddings.py', 'model_files.py']
VARIANT = 'Agentless complete file localization; local Qwen3-8B Q4_K_M + Qwen3-Embedding-0.6B'


def protocol_identity(identity):
    """Only sample selection changes between the smoke and full evaluation."""
    result = dict(identity)
    result.pop('selection_sha256', None)
    result['config'] = {k: v for k, v in identity['config'].items() if k != 'selection_manifest'}
    return result


def check_smoke(folder, identity):
    folder = Path(folder)
    verification = json.loads((folder / 'verification.json').read_text())
    summary = json.loads((folder / 'summary.json').read_text())
    previous = json.loads((folder / 'provenance.json').read_text())
    if (verification['status'] != 'passed' or not verification['complete'] or
            verification['selected_samples'] != 6 or verification['successful'] != 6 or
            verification['failed'] or summary['pending_samples'] or
            summary['status'] != 'completed' or summary['successful_samples'] != 6 or summary['failed_samples'] or
            previous['identity_sha256'] != digest(previous['identity']) or
            previous['identity']['config']['selection_manifest'] != identity['config']['smoke_selection_manifest'] or
            verification['selection_sha256'] != previous['identity']['selection_sha256'] or
            verification['identity_sha256'] != previous['identity_sha256'] or
            protocol_identity(previous['identity']) != protocol_identity(identity)):
        raise ValueError('Full Agentless run requires audited 6/6 smoke with identical protocol')
    expected_files = {p.relative_to(folder).as_posix() for p in (folder / 'cases').rglob('*.json')}
    expected_files.update(('provenance.json', 'summary.json', 'samples.json', 'selection.json', 'effective_config.json'))
    audited = verification.get('artifact_sha256', {})
    if set(audited) != expected_files or any(sha256_file(folder / p) != checksum for p, checksum in audited.items()):
        raise ValueError('Smoke artifacts changed after independent verification')
    return {'folder': str(folder.resolve()), 'verification_sha256': sha256_file(folder / 'verification.json'),
            'identity_sha256': previous['identity_sha256']}


def localize(query, documents, author, generator, embedder, case, config):
    """Source-only inference; evaluation labels never enter this function."""
    paths = [d['file_path'] for d in documents]
    structure = build_structure(documents, author=author)
    raw_files = generator.complete(make_messages(query, structure, author=author, stage='files'), 'files')
    model_ranking, parsed = parse_file_response(raw_files, paths)
    write_json(case / 'file_localization.json', {
        'raw_response': raw_files, 'ranking': model_ranking, 'parse_audit': parsed})
    # Preserve the second branch even when the first returned no valid path;
    # either branch may independently supply final candidates in the author flow.
    raw_irrelevant = generator.complete(
        make_messages(query, structure, author=author, stage='irrelevant'), 'irrelevant')
    retained, parsed = filter_irrelevant_response(raw_irrelevant, paths)
    write_json(case / 'irrelevant.json', {
        'raw_response': raw_irrelevant, 'retained_files': retained, 'parse_audit': parsed})
    allowed = set(retained)
    chunks = build_chunks([d for d in documents if d['file_path'] in allowed], author=author,
                          chunk_size=config['chunk_tokens'], chunk_overlap=config['chunk_overlap'])
    try:
        retrieval_ranking, retrieval = embedder.retrieve(query, chunks)
    except ValueError as error:
        if 'exceeds' in str(error) and 'tokens' in str(error):
            raise SampleFailure(str(error)) from error
        raise
    write_json(case / 'retrieval.json', retrieval)
    ranking = combine_rankings(model_ranking, retrieval_ranking, config['combine_top_n'])
    return {'ranking': ranking, 'model_ranking': model_ranking, 'retrieval_ranking': retrieval_ranking,
            'retained_files': len(retained), 'retrieval_chunks': len(chunks),
            'model_calls': generator.calls, 'query_truncated': False}


def run(project, config, output, *, check_only=False, smoke_run=None):
    project = Path(project).resolve()
    base = json.loads((project / config['base_config']).read_text())
    validate_config(base)
    if (base['dataset'] != 'swe_bench_formatted' or base['query_fields'] != ['body'] or
            base['extensions'] != ['.py'] or base['top_k'] != 10 or
            (config['chunk_tokens'], config['chunk_overlap'], config['retrieval_chunk_limit'],
             config['combine_top_n']) != (512, 0, 100, 3)):
        raise ValueError('Agentless requires frozen SWE body-only Python and author retrieval/merge protocol')
    selected, selection = select_reports(project, config, base, max_samples=5000)
    if len(selected) not in (6, 2294):
        raise ValueError('Agentless permits only the predeclared smoke6 and full2294')
    required_selection = ('1693728e6764a4d411928ee098d214499d2ac37185105671dacc54a84cacb0c6'
                          if len(selected) == 6 else
                          '59d45872c142bbf250a95c9b4fb2ecbdcdd53ac6dca865e5ce05f8c33d52e539')
    if selection['selection_sha256'] != required_selection:
        raise ValueError('Agentless selection is not the frozen smoke/full cohort')
    reference = json.loads((project / config['selection_manifest']).read_text())
    selection['selection_rule'] = reference['selection_rule']
    author = AuthorCode(project / config['author_checkout'])
    if check_only:
        return {'selected_samples': len(selected), 'selection_sha256': selection['selection_sha256'],
                'author': author.provenance, 'configuration': config}
    folder = (project / output).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / '.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    embedder = None
    try:
        generator = LocalGenerator(project, config)
        embedder = AgentlessEmbedding(project, config['embedding'])
        identity = {'config': config, 'base': base, 'selection_sha256': selection['selection_sha256'],
                    'author': author.provenance, 'generation': generator.identity,
                    'embedding': embedder.identity,
                    'dependencies': {name: version(name) for name in
                                     ('llama-index-core', 'tiktoken', 'numpy', 'transformers', 'torch', 'datasets')},
                    'dependency_manifest_sha256': sha256_file(project / '.runtime/agentless-deps/environment.json'),
                    'implementation': {name: sha256_file(Path(__file__).with_name(name)) for name in MODULES}}
        smoke = None
        if len(selected) > 6:
            if len(selected) != 2294 or smoke_run is None:
                raise ValueError('Only frozen full2294 is authorized after the six-project smoke')
            smoke = check_smoke(project / smoke_run, identity)
        provenance = {'identity': identity, 'identity_sha256': digest(identity), 'variant': VARIANT,
                      'scope': 'local model and common candidate adaptation; not original paper-score replication',
                      'created_at': datetime.now(timezone(timedelta(hours=8))).isoformat(), 'smoke_gate': smoke}
        if (folder / 'provenance.json').exists():
            if json.loads((folder / 'provenance.json').read_text())['identity'] != identity:
                raise ValueError('Resume identity differs; preserve old results and use a new run directory')
        else:
            write_json(folder / 'provenance.json', provenance)
            write_json(folder / 'selection.json', selection)
            write_json(folder / 'effective_config.json', {'agentless': config, 'base': base})
            frozen = folder / 'implementation'
            frozen.mkdir(exist_ok=True)
            for name in MODULES:
                (frozen / name).write_bytes(Path(__file__).with_name(name).read_bytes())
        records = []

        def checkpoint():
            summary = aggregate_results(records, 10, len(selected))
            if summary['status'] == 'completed' and summary['failed_samples']:
                summary['status'] = 'completed_with_failures'
            summary.update(variant=VARIANT, identity_sha256=provenance['identity_sha256'],
                           output_limit=6, primary_cutoff=10, no_ranking_padding=True)
            write_checkpoints(folder, records, summary)
            return summary

        summary = checkpoint()
        for position, sample in enumerate(selected, 1):
            row = sample['report']
            case = folder / 'cases' / f'{position:04d}'
            case.mkdir(parents=True, exist_ok=True)
            entry = {'position': position, 'dataset_row': sample['dataset_row'],
                     'repository': row['repo_name'], 'issue_id': row['issue_id'],
                     'before_fix_sha': row['before_fix_sha']}
            terminal = case / 'record.json'
            if terminal.exists():
                record = json.loads(terminal.read_text())
                if any(record.get(k) != value for k, value in entry.items()):
                    raise ValueError('Resume sample identity differs')
                if record['status'] == 'ok' and sha256_file(folder / record['result_file']) != record['result_sha256']:
                    raise ValueError('Committed result checksum differs')
                records.append(record)
                summary = checkpoint()
                continue
            print(f'[{position}/{len(selected)}] Agentless {row["repo_name"]} #{row["issue_id"]}', flush=True)
            write_json(folder / 'progress.json', {**entry, 'status': 'running', 'completed': len(records),
                       'selected': len(selected), 'updated_at': datetime.now(timezone.utc).isoformat()})
            started = time.monotonic()
            record = dict(entry)
            generator.start_case(case)
            try:
                _, gold, query = prepare_report(row, {**base, 'repository': row['repo_name'], 'issue_id': row['issue_id']})
                source, manifest = get_snapshot(project, row['repo_name'], row['before_fix_sha'])
                documents, skipped = collect_files(source, manifest, base)
                inputs = {'query': query, 'source_commit': row['before_fix_sha'],
                          'candidate_files': [{'file_path': d['file_path'], 'sha256': d['sha256']} for d in documents]}
                write_json(case / 'inputs.json', inputs)
                result = localize(query, documents, author, generator, embedder, case, config)
                pool = {d['file_path'] for d in documents}
                if not set(result['ranking']).issubset(pool):
                    raise RuntimeError('Agentless ranking escaped the candidate pool')
                result.update(**entry, **inputs, gold_files=gold,
                              metrics=ranking_metrics(result['ranking'], gold, 10),
                              missing_gold=sorted(set(gold) - pool), skipped_files=skipped)
                write_json(case / 'result.json', result)
                record.update(status='ok', metrics=result['metrics'], missing_gold=result['missing_gold'],
                              indexed_files=len(documents), query_truncated=False,
                              result_file=(case / 'result.json').relative_to(folder).as_posix(),
                              result_sha256=sha256_file(case / 'result.json'))
                print('  ranking:', result['ranking'], flush=True)
            except SampleFailure as error:
                record.update(status='failed', error_type=type(error).__name__, error=str(error))
                write_json(case / 'error.json', {**record, 'traceback': traceback.format_exc()})
                print('  FAILED:', str(error), flush=True)
            except Exception as error:
                write_json(folder / 'infrastructure_error.json', {**entry, 'error_type': type(error).__name__,
                           'error': str(error), 'traceback': traceback.format_exc()})
                raise
            record.update(elapsed_seconds=time.monotonic() - started, model_calls=generator.calls)
            write_json(terminal, record)
            records.append(record)
            summary = checkpoint()
        write_json(folder / 'progress.json', {'status': summary['status'], 'completed': len(records),
                   'selected': len(selected), 'updated_at': datetime.now(timezone.utc).isoformat()})
        return folder, summary
    finally:
        if embedder is not None:
            embedder.close()
        lock.close()
