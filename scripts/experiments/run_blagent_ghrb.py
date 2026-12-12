"""Run the independently versioned BLAgent Java adaptation on GHRB.

No historical Python results or author files are modified. `serve` starts an
owned local BF16 server but does not run experiments; the outer queue owns it.
"""
import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
import traceback

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / p) for p in
    ('.runtime/blagent-deps', '.runtime/rrl-deps', '.runtime/igsil-deps', 'src',
     'scripts/experiments', 'scripts/analysis')]
from bug_localization import blagent
from bug_localization.ast_chunking import RoutingChunkCache
from bug_localization.batch import aggregate_results, write_checkpoints, write_json
from bug_localization.blagent_ghrb import (
    JAVA_PROTOCOL, audit_source_fallbacks, case_inputs, java_author_modules, load_selection, source_context)
from bug_localization.blagent_runtime import ServerGenerator
from bug_localization.bm25 import ranking_metrics
from bug_localization.embeddings import digest, LocalEmbedder
from bug_localization.model_files import required_model_files
from bug_localization.snapshot import sha256_file
from run_blagent_parallel import partitions
from audit_blagent import audit as audit_agent

VARIANT = 'BLAgent author SAS/EAR adaptation; Java tools/prompts; GHRB unpatched buggy commits with audited invalid-source representation; Qwen3-8B BF16; Qwen AST64; bounded-v2; not original paper configuration'
IMPLEMENTATION = ('blagent.py', 'blagent_bench4bl.py', 'blagent_ghrb.py', 'blagent_recovery.py', 'blagent_runtime.py',
                  'ast_chunking.py', 'embeddings.py', 'chunking.py', 'languages.py', 'chunk_cache.py',
                  'bm25.py', 'vector.py', 'batch.py', 'snapshot.py', 'ghrb_inputs.py', 'model_files.py')
MODEL_OUTCOME_ERRORS = frozenset({
    'BLAgent per-case model call budget exceeded',
    'BLAgent context overflow; no silent truncation',
    'Inference truncated or exhausted the output budget',
    'Empty model response',
    'Both BLAgent query transformations must succeed',
    'Agent requested a file outside the retrieved candidates',
    'SAS returned scores without any real skeleton inspection',
    'SAS output remains invalid after bounded correction',
    'No successful skeleton inspection; cannot finalize SAS',
    'EAR report plus evidence exceeds context even after explicit compaction',
    'EAR correction prompt exceeds context',
    'Original bug report leaves no EAR evidence budget',
    'Exact EAR anchors exceed per-file budget',
})


def is_model_outcome_error(error):
    """Allow only identified model-budget/output errors as zero-score outcomes.

    Cache JSON errors, source/inventory checks, and arbitrary ValueErrors must
    stop pending. EAR JSON/schema errors qualify only inside its model-response
    parser, rather than by their broadly reused exception class.
    """
    if isinstance(error, ValueError) and str(error) in MODEL_OUTCOME_ERRORS:
        return True
    if isinstance(error, (ValueError, KeyError, TypeError)):
        trace = error.__traceback__
        while trace is not None:
            if trace.tb_frame.f_code is blagent.parse_ranking.__code__:
                return True
            trace = trace.tb_next
    return False


def read(path):
    return json.loads(Path(path).read_text())


def scientific(config):
    return {k: v for k, v in config.items() if k not in
            {'selection_manifest', 'require_full_dataset', 'repositories', 'limit'}}


def check(config):
    base, selected, selection = load_selection(PROJECT, config)
    semantic = read(PROJECT / config['semantic_config'])
    if semantic['prefix_max_tokens'] != 64 or semantic['gpu_count'] != 1:
        raise ValueError('BLAgent Java uses the frozen AST64/single-GPU encoder protocol')
    for root in (PROJECT / config['generation_model'], PROJECT / semantic['model_path']):
        required_model_files(root)
    manifest = read(PROJECT / config['server_manifest'])
    if not Path(manifest['gguf_path']).is_file():
        raise ValueError('Missing prepared BF16 GGUF model')
    with java_author_modules(PROJECT, config) as (modules, author_hashes):
        return {'status': 'passed', 'samples': len(selected), 'selection_sha256': selection['selection_sha256'],
                'java_protocol': JAVA_PROTOCOL, 'author_revision': blagent.REVISION,
                'author_files_sha256': author_hashes, 'java_prompt_identity': modules['java_prompt_identity'], 'variant': VARIANT,
                'source_provider': base.get('source_provider', 'ghrb_local_buggy_commit'), 'server_running_required': False}


def worker(config, folder):
    base, selected, selection = load_selection(PROJECT, config)
    semantic = read(PROJECT / config['semantic_config'])
    folder.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        lock = stack.enter_context((folder / '.lock').open('w'))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        modules, author_hashes = stack.enter_context(java_author_modules(PROJECT, config))
        generator = ServerGenerator(PROJECT, config)
        # The encoder's constructor writes its shared model metadata/database.
        with Path(config['retrieval_lock']).open('a') as retrieval_lock:
            fcntl.flock(retrieval_lock, fcntl.LOCK_EX)
            embedder = LocalEmbedder(PROJECT, semantic)
        stack.callback(embedder.close)
        cache = RoutingChunkCache(PROJECT, embedder.tokenizer, semantic, embedder.fingerprint)
        identity = {'config': config, 'base': base, 'embedding': embedder.identity,
                    'generation': generator.identity, 'selection_sha256': selection['selection_sha256'],
                    'author_revision': blagent.REVISION, 'author_files_sha256': author_hashes,
                    'java_prompt_identity': modules['java_prompt_identity'],
                    'implementation': {p: sha256_file(PROJECT / 'src/bug_localization' / p) for p in IMPLEMENTATION},
                    'runner_sha256': sha256_file(Path(__file__)),
                    'dependencies': {p: version(p) for p in ('langchain', 'langchain-core', 'tree-sitter', 'tree-sitter-java')}}
        provenance = {'identity': identity, 'identity_sha256': digest(identity), 'variant': VARIANT}
        if (folder / 'provenance.json').exists() and read(folder / 'provenance.json') != provenance:
            raise ValueError('Java BLAgent resume identity changed')
        write_json(folder / 'provenance.json', provenance)
        write_json(folder / 'selection.json', selection)
        write_json(folder / 'effective_config.json', {'blagent': config, 'base': base, 'semantic': semantic})
        write_json(folder / 'server_properties.json', generator.server_properties)
        records = []

        def checkpoint():
            summary = aggregate_results(records, 10, len(selected))
            if summary['status'] == 'completed' and summary['failed_samples']:
                summary['status'] = 'completed_with_failures'
            summary.update(variant=VARIANT, identity_sha256=provenance['identity_sha256'])
            write_checkpoints(folder, records, summary)
            return summary

        checkpoint()
        for position, sample in enumerate(selected, 1):
            row = sample['report']
            case = folder / 'cases' / f'{position:04d}'
            case.mkdir(parents=True, exist_ok=True)
            entry = {k: selection['samples'][position - 1][k] for k in
                     ('position', 'dataset_row', 'repository', 'issue_id', 'before_fix_sha')}
            terminal = case / 'record.json'
            if terminal.exists():
                record = read(terminal)
                if any(record.get(k) != v for k, v in entry.items()):
                    raise ValueError('Java BLAgent resume report identity changed')
                if record['status'] == 'ok' and sha256_file(folder / record['result_file']) != record['result_sha256']:
                    raise ValueError('Java BLAgent result checksum mismatch')
                records.append(record)
                continue
            if any(case.iterdir()):
                # An interrupted call may already have an audit/checkpoint. Keep
                # the entire attempt intact and rerun in a fresh case directory.
                archive = folder / 'incomplete_attempts' / case.name
                archive.mkdir(parents=True, exist_ok=True)
                number = 1
                while (archive / f'{number:04d}').exists():
                    number += 1
                case.rename(archive / f'{number:04d}')
                case.mkdir()
            print(f'[{position}/{len(selected)}] {row["repo_name"]} #{row["issue_id"]}', flush=True)
            record = dict(entry)
            started = time.monotonic()
            generator.start_case(case)

            def stop_failure(error, stage):
                write_json(case / 'error.json', {**record, 'status': 'pending',
                    'error_type': type(error).__name__, 'error': str(error),
                    'failure_stage': stage, 'traceback': traceback.format_exc()})
                summary = checkpoint()
                summary.update(status='stopped_infrastructure_failure', error=str(error), failure_stage=stage)
                write_json(folder / 'summary.json', summary)

            try:
                gold, query, documents, skipped, inputs = case_inputs(PROJECT, row, base)
                write_json(case / 'inputs.json', inputs)
            except Exception as error:
                stop_failure(error, 'source_and_input_validation')
                raise
            try:
                with source_context(documents, case):
                    result = blagent.localize(query, documents, modules, generator, embedder, cache, case, config)
                available = {d['file_path'] for d in documents}
                metrics = ranking_metrics(result['ranking'], gold, 10)
                result.update(**entry, **inputs, metrics=metrics,
                    phase1_metrics=ranking_metrics(result['phase1_ranking'], gold, 10),
                    missing_gold=sorted(set(gold) - available), skipped_files=skipped)
                write_json(case / 'result.json', result)
                record.update(status='ok', metrics=metrics, missing_gold=result['missing_gold'],
                    indexed_files=len(documents), result_file=(case / 'result.json').relative_to(folder).as_posix(),
                    result_sha256=sha256_file(case / 'result.json'))
            except Exception as error:
                failure = {**record, 'status': 'failed', 'error_type': type(error).__name__,
                           'error': str(error), 'traceback': traceback.format_exc()}
                write_json(case / 'error.json', failure)
                if not is_model_outcome_error(error):
                    stop_failure(error, 'localization_runtime')
                    raise  # Never turn an infrastructure outage into many zero-score reports.
                record.update(status='failed', error_type=type(error).__name__, error=str(error))
                print('FAILED:', type(error).__name__, str(error), flush=True)
            record.update(elapsed_seconds=time.monotonic() - started, model_calls=generator.calls)
            write_json(terminal, record)
            records.append(record)
            checkpoint()
        return checkpoint()


def merge(folder, selection, groups, config):
    records, identities = [], []
    for number, (indices, _) in enumerate(groups):
        child = folder / 'workers' / str(number)
        if (child / 'provenance.json').exists():
            identities.append(read(child / 'provenance.json'))
        if not (child / 'samples.json').exists():
            continue
        for row in read(child / 'samples.json'):
            index = indices[row['position'] - 1]
            entry = selection['samples'][index]
            if any(row[k] != entry[k] for k in ('dataset_row', 'repository', 'issue_id', 'before_fix_sha')):
                raise ValueError('Java BLAgent worker report mismatch')
            case = folder / 'cases' / f'{index + 1:04d}'
            case.mkdir(parents=True, exist_ok=True)
            source = child / 'cases' / f'{row["position"]:04d}'
            record = {**row, 'position': index + 1, 'source_worker': number, 'source_position': row['position']}
            terminal = case / 'record.json'
            if terminal.exists():
                saved = read(terminal)
                if any(saved[k] != record[k] for k in ('status', 'dataset_row', 'source_worker', 'source_position')):
                    raise ValueError('A merged terminal report changed')
                records.append(saved)
                continue
            for artifact in source.iterdir():
                if artifact.name in {'result.json', 'record.json'} or artifact.name.endswith('.tmp'):
                    continue
                destination = case / artifact.name
                if not destination.exists():
                    destination.symlink_to(artifact.resolve())
            if row['status'] == 'ok':
                if sha256_file(source / 'result.json') != row['result_sha256']:
                    raise ValueError('Worker result checksum mismatch')
                write_json(case / 'result.json', {**read(source / 'result.json'), 'position': index + 1})
                record.update(result_file=(case / 'result.json').relative_to(folder).as_posix(),
                              result_sha256=sha256_file(case / 'result.json'))
            write_json(terminal, record)
            records.append(record)
    records.sort(key=lambda r: r['position'])
    if len({r['position'] for r in records}) != len(records):
        raise ValueError('Duplicate merged Java BLAgent report')
    summary = aggregate_results(records, 10, len(selection['samples']))
    if summary['status'] == 'completed' and summary['failed_samples']:
        summary['status'] = 'completed_with_failures'
    summary.update(variant=VARIANT, workers=len(groups))
    write_checkpoints(folder, records, summary)
    if len(identities) == len(groups):
        first = identities[0]['identity']
        for other in identities[1:]:
            for key in ('generation', 'embedding', 'implementation', 'author_files_sha256',
                        'java_prompt_identity', 'base', 'runner_sha256'):
                if first[key] != other['identity'][key]:
                    raise ValueError('Worker scientific identities differ: ' + key)
        identity = {**first, 'config': config, 'selection_sha256': selection['selection_sha256']}
        write_json(folder / 'provenance.json', {'identity': identity, 'identity_sha256': digest(identity),
            'variant': VARIANT, 'worker_provenance_sha256': [sha256_file(folder / 'workers' / str(i) / 'provenance.json')
                                                          for i in range(len(groups))]})
    return summary


def audit(folder):
    config = read(folder / 'effective_config.json')['blagent']
    base, selected, selection = load_selection(PROJECT, config)
    if selection != read(folder / 'selection.json'):
        raise ValueError('Merged selection changed')
    try:
        report = audit_agent(folder)
        fallback_calls = fallback_files = 0
        for sample, record in zip(selected, read(folder / 'samples.json')):
            case = folder / 'cases' / f'{record["position"]:04d}'
            if not (case / 'inputs.json').exists():
                if record['status'] == 'ok':
                    raise ValueError('Successful report lacks input provenance')
                continue
            gold, _, documents, _, inputs = case_inputs(PROJECT, sample['report'], base)
            if inputs != read(case / 'inputs.json'):
                raise ValueError('GHRB source, query, or candidate inventory changed')
            if record['status'] == 'ok' and read(case / 'result.json')['gold_files'] != gold:
                raise ValueError('GHRB labels changed')
            fallback = audit_source_fallbacks(case, documents)
            fallback_calls += fallback['fallback_calls']
            fallback_files += fallback['affected_file_count']
    except Exception as error:
        write_json(folder / 'verification.json', {'status': 'failed', 'error': str(error),
                                                'java_protocol': JAVA_PROTOCOL})
        raise
    report.update(java_protocol=JAVA_PROTOCOL, original_labels_and_failure_denominator_preserved=True,
                  ghrb_source_query_candidate_audit=True, variant=VARIANT,
                  java_source_fallback_calls=fallback_calls, java_source_fallback_file_instances=fallback_files)
    write_json(folder / 'verification.json', report)
    return report


def validate_gate_failures(records, accepted_budget_failures=False):
    failures = [record for record in records if record['status'] == 'failed']
    if not failures:
        return
    allowed = ('Inference truncated or exhausted the output budget',
               'BLAgent context overflow', 'BLAgent per-case model call budget exceeded')
    if (not accepted_budget_failures or not any(r['status'] == 'ok' for r in records)
            or any(r.get('error_type') != 'ValueError' or not r.get('error', '').startswith(allowed)
                   for r in failures)):
        raise ValueError('Java smoke failed: fix infrastructure/parsing failures; budget failures need explicit reviewed acceptance')


def run(config, folder, gate=None, accept_smoke_budget_failures=False):
    check(config)
    _, _, selection = load_selection(PROJECT, config)
    if len(selection['samples']) < 2:
        raise ValueError('Parallel BLAgent needs at least two reports')
    if config.get('require_full_dataset') and gate is None:
        raise ValueError('Full GHRB run requires an audited Java smoke gate')
    if gate:
        verified = audit(gate)
        if verified['samples'] < 3:
            raise ValueError('Require at least three audited Java smoke reports')
        validate_gate_failures(read(gate / 'samples.json'), accept_smoke_budget_failures)
        if scientific(read(gate / 'effective_config.json')['blagent']) != scientific(config):
            raise ValueError('Smoke and full Java BLAgent scientific configurations differ')
        for name, checksum in read(gate / 'provenance.json')['identity']['implementation'].items():
            if sha256_file(PROJECT / 'src/bug_localization' / name) != checksum:
                raise ValueError('Implementation changed after Java smoke gate')
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {'config': config, 'selection_sha256': selection['selection_sha256'],
                'accepted_reviewed_smoke_budget_failures': accept_smoke_budget_failures,
                'runner_sha256': sha256_file(Path(__file__)),
                'implementation_sha256': {n: sha256_file(PROJECT / 'src/bug_localization' / n) for n in IMPLEMENTATION}}
    with (folder / '.parallel.lock').open('w') as lock, ExitStack() as stack:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (folder / 'protocol.json').exists() and read(folder / 'protocol.json') != protocol:
            raise ValueError('Parallel Java BLAgent resume protocol changed')
        write_json(folder / 'protocol.json', protocol)
        write_json(folder / 'selection.json', selection)
        write_json(folder / 'effective_config.json', {'blagent': config})
        groups = partitions(selection, 2)
        processes = []
        state = {'status': 'running', 'started_at': datetime.now(timezone.utc).isoformat(),
                 'gate': str(gate) if gate else None, 'variant': VARIANT}
        try:
            for number, (_, subset) in enumerate(groups):
                child = folder / 'workers' / str(number)
                child.mkdir(parents=True, exist_ok=True)
                manifest = folder / f'selection_worker{number}.json'
                write_json(manifest, subset)
                settings = {**config, 'selection_manifest': str(manifest), 'require_full_dataset': False}
                target = folder / f'config_worker{number}.json'
                write_json(target, settings)
                log = stack.enter_context((child / 'run.log').open('a'))
                env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', TOKENIZERS_PARALLELISM='false',
                           CUDA_VISIBLE_DEVICES=config['cuda_visible_devices'])
                processes.append(subprocess.Popen([sys.executable, '-u', str(Path(__file__)), 'worker',
                    '--config', str(target), '--output', str(child)], cwd=PROJECT, env=env,
                    stdout=log, stderr=subprocess.STDOUT))
            write_json(folder / 'workers.json', [{'worker': i, 'pid': p.pid} for i, p in enumerate(processes)])
            while any(p.poll() is None for p in processes):
                failed = [p.returncode for p in processes if p.poll() is not None and p.returncode != 0]
                if failed:
                    raise RuntimeError('Java BLAgent worker stopped; inspect worker logs before resuming')
                summary = merge(folder, selection, groups, config)
                state.update({k: summary[k] for k in ('attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')})
                write_json(folder / 'automation_status.json', state)
                time.sleep(10)
            if any(p.returncode != 0 for p in processes):
                raise RuntimeError('Java BLAgent worker failed')
            summary = merge(folder, selection, groups, config)
            if summary['pending_samples']:
                raise RuntimeError('Java BLAgent workers left unprocessed reports')
            audit(folder)
            state.update(status=summary['status'], finished_at=datetime.now(timezone.utc).isoformat(),
                         **{k: summary[k] for k in ('attempted_samples', 'successful_samples', 'failed_samples', 'pending_samples')})
            write_json(folder / 'automation_status.json', state)
            return state
        except BaseException as error:
            state.update(status='stopped_error', error=repr(error))
            write_json(folder / 'automation_status.json', state)
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            raise


def serve(config, folder):
    """Start a private server, recording ownership in this run only."""
    manifest = read(PROJECT / config['server_manifest'])
    model = Path(manifest['gguf_path'])
    server = PROJECT / '.runtime/llama/rrl-cuda-build/bin/llama-server'
    if sha256_file(model) != manifest['gguf_sha256'] or sha256_file(server) != manifest['server_sha256']:
        raise ValueError('Prepared BLAgent server/model checksum mismatch')
    with socket.socket() as connection:
        if connection.connect_ex(('127.0.0.1', 8099)) == 0:
            raise ValueError('Port 8099 already occupied; do not replace another service')
    command = [str(server), '-m', str(model), '--alias', 'blagent-qwen3-8b-bf16',
        '--host', '127.0.0.1', '--port', '8099', '-c', '65536', '-np', '2', '-ngl', '99',
        '--split-mode', 'layer', '--tensor-split', config['server_tensor_split'], '-b', '1024',
        '-ub', '128', '-fa', 'off', '--cache-type-k', 'f16', '--cache-type-v', 'f16',
        '--cont-batching', '--no-context-shift', '--cache-ram', '1024', '-t', '8']
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / 'server.log').open('a') as log:
        process = subprocess.Popen(command, cwd=PROJECT,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=config['cuda_visible_devices']),
            stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    record = {'pid': process.pid, 'command': command, 'cuda_visible_devices': config['cuda_visible_devices'],
              'manifest_sha256': sha256_file(PROJECT / config['server_manifest'])}
    write_json(folder / 'server_process.json', record)
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'run', 'worker', 'audit', 'serve'])
    parser.add_argument('--config', type=Path, default=Path('configs/experiments/blagent_ghrb_full_20261203.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--accept-smoke-budget-failures', action='store_true',
                        help='After reviewing the audited smoke, accept only explicit generation/context-budget failures')
    args = parser.parse_args()
    config = read(PROJECT / args.config)
    folder = (PROJECT / args.output).resolve()
    if args.action == 'check':
        result = check(config)
    elif args.action == 'worker':
        result = worker(config, folder)
    elif args.action == 'audit':
        result = audit(folder)
    elif args.action == 'serve':
        result = serve(config, folder)
    else:
        result = run(config, folder, (PROJECT / args.gate).resolve() if args.gate else None,
                     args.accept_smoke_budget_failures)
    print(json.dumps(result, ensure_ascii=False, indent=2))
