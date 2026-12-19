"""Minimal Java BLAgent worker for the formal GHRB comparison."""
from hyrer.paths import ROOT as PROJECT, module_file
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


from hyrer.baselines import blagent


from hyrer.retrieval.ast_chunking import RoutingChunkCache


from hyrer.data.batch import aggregate_results, write_checkpoints, write_json


from hyrer.baselines.blagent_ghrb import (
    JAVA_PROTOCOL, audit_source_fallbacks, case_inputs, java_author_modules, load_selection, source_context)


from hyrer.baselines.blagent_runtime import ServerGenerator


from hyrer.retrieval.bm25 import ranking_metrics


from hyrer.retrieval.embeddings import digest, LocalEmbedder


from hyrer.model_files import required_model_files


from hyrer.data.snapshot import sha256_file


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
                    'implementation': {p: sha256_file(module_file(p)) for p in IMPLEMENTATION},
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
