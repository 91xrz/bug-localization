"""Move the stopped SWE2294 run to the prefetch implementation at a case boundary.

Re-run the same command after an interruption. The journal records the original
and staged bytes of every replaced file, and the active manifest is installed
only after all staged terminals and checkpoints. No model or graph is loaded.
"""

import argparse
import copy
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization import locagent_full as full
from bug_localization.snapshot import sha256_file

RUN = PROJECT / 'results/locagent/20261211_full_swe/run'
ID = '20261212-prefetch'
OLD_IDENTITY = '43c74871b49fb24a8df87815c051e3c4a5d225b210d82c54d781fae916300f5f'
RUNNER = 'src/bug_localization/locagent_full.py'
PREFETCH = 'src/bug_localization/locagent_prefetch.py'
MANIFEST = 'manifest.json'
CHECKPOINTS = ('predictions.jsonl', 'progress.json', 'summary.json')
SCOPE = 'Prepare the next case graph offline while generation remains sequential'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure_dir(path):
    if not path.exists():
        ensure_dir(path.parent)
        path.mkdir()
        sync_dir(path.parent)


def install(path, data):
    ensure_dir(path.parent)
    temporary = path.with_name('.' + path.name + '.prefetch-tmp')
    with temporary.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)
    sync_dir(path.parent)


def install_json(path, value):
    install(path, (json.dumps(value, ensure_ascii=True, indent=2) + '\n').encode())


def checked_path(root, relative):
    path = root / relative
    require(path.resolve().is_relative_to(root.resolve()), f'Path escapes {root}: {relative}')
    return path


def file_hash(path):
    return sha256_file(path) if path.exists() else None


def new_manifest(project, maintenance, original):
    require(original['identity_sha256'] == full.digest(original['identity']) == OLD_IDENTITY,
            'Unexpected original run identity')
    old_impl = original['implementation_sha256']
    require(old_impl == original['identity']['implementation_sha256'], 'Manifest implementation hashes disagree')
    require(RUNNER in old_impl and PREFETCH not in old_impl
            and set(full.IMPLEMENTATIONS) == set(old_impl) | {PREFETCH}, 'Unexpected implementation change set')
    for relative, expected in old_impl.items():
        archive = checked_path(maintenance / 'original_code', relative)
        require(sha256_file(archive) == expected, f'Original implementation archive differs: {relative}')
        if relative != RUNNER:
            require(sha256_file(project / relative) == expected, f'Unexpected implementation change: {relative}')
    runner_sha = sha256_file(project / RUNNER)
    require(runner_sha != old_impl[RUNNER], 'Prefetch runner has not been installed')
    impl = {**old_impl, RUNNER: runner_sha, PREFETCH: sha256_file(project / PREFETCH)}

    config = original['config']
    require(full.digest(config) == original['config_sha256']
            and full.protocol_config(config) == original['identity']['config'], 'Frozen run config differs')
    for key in ('records', 'data_manifest'):
        expected = original[key + '_sha256']
        require(sha256_file(project / config[key]) == original['identity'][key + '_sha256'] == expected,
                f'Frozen {key} differs')
    server = full.read(project / config['server_manifest'])
    require(full.stable_model_identity(server) == original['identity']['model'], 'Frozen generation model differs')
    updated = copy.deepcopy(original)
    updated['implementation_sha256'] = updated['identity']['implementation_sha256'] = impl
    updated['identity_sha256'] = full.digest(updated['identity'])
    updated['implementation_transitions'].append({
        'id': ID, 'manifest': f'../maintenance/{ID}/transition.json', 'scope': SCOPE,
    })
    return updated


def prior_provenance(run, original, original_manifest_sha):
    """Verify the preceding audit migration and recover its per-case provenance."""
    chain = original['implementation_transitions']
    require(bool(chain), 'Original audit transition is missing')
    parent = original['generation_identity_sha256_before_transition']
    historical_cases, historical_artifacts, transitions = {}, {}, {}
    for entry in chain:
        path = (run / entry['manifest']).resolve()
        require(path.is_relative_to(run.parent / 'maintenance'), 'Prior transition escapes maintenance archive')
        previous = full.read(path)
        require(previous['id'] == entry['id'] and previous['old_identity_sha256'] == parent,
                f'Prior transition chain disagrees: {path}')
        parent = previous['new_identity_sha256']
        old_manifest = path.parent / 'original_artifacts/run/manifest.json'
        require(sha256_file(old_manifest) == previous['old_manifest_sha256'], 'Earlier original manifest differs')
        transitions[entry['manifest']] = sha256_file(path)
        for case in previous['case_revalidation']:
            historical_cases[case['instance_id']] = (entry['id'], previous['old_identity_sha256'], case)
            folder = old_manifest.parent / 'cases' / case['instance_id']
            for filename, expected in (('terminal.json', case['old_terminal_sha256']),
                                       ('audit.json', case['old_audit_sha256'])):
                require(file_hash(folder / filename) == expected, f'Earlier archived file differs: {folder / filename}')
            # One earlier case generated its prediction before the audit repair,
            # but had no old terminal or archived case metadata. Its prediction
            # was pinned in the earlier transition's live evidence inventory.
            if case['old_terminal_sha256'] is not None or (folder / 'prediction.json').exists():
                require(sha256_file(folder / 'prediction.json') == case['prediction_sha256_unchanged'],
                        f'Earlier archived prediction differs: {folder}')
        historical_artifacts.update(previous['generation_artifacts_sha256'])
    require(parent == OLD_IDENTITY and previous['new_manifest_sha256'] == original_manifest_sha,
            'Current original manifest differs from the prior transition')
    return historical_cases, historical_artifacts, transitions


def case_boundary(run, records, expected_completed):
    cases = run / 'cases'
    fields = {'input.json', 'phase.json', 'index.log', 'source_graph.json', 'worker.log', 'worker_error.json'}
    terminals = {path.parent.name for path in cases.glob('*/terminal.json')}
    selected_ids = [record['instance_id'] for record in records]
    selected = set(selected_ids)
    completed = len(terminals)
    require(0 < completed < len(records) and set(selected_ids[:completed]) == terminals,
            'Terminals must form a nonempty prefix with cases still pending')
    if expected_completed is not None:
        require(completed == expected_completed, f'Expected {expected_completed} completed cases, found {completed}')
    for folder in cases.iterdir():
        require(folder.is_dir() and folder.name in selected, f'Unexpected entry in cases: {folder}')
        if folder.name in terminals:
            continue
        unsafe = [path for path in folder.iterdir() if path.name not in fields and not (
            path.name == 'attempts' and path.is_dir() and not any(p.is_file() for p in path.rglob('*')))]
        require(not unsafe, f'Pending case has generation or unexpected evidence: {unsafe}')
    return completed


def verify_evidence(run, records, original_dir, terminal_hashes, historical_cases, historical_artifacts):
    predictions, evidence, terminals = [], {}, []
    for position, record in enumerate(records, 1):
        name = record['instance_id']
        relative = f'cases/{name}/terminal.json'
        old_terminal = original_dir / relative
        require(sha256_file(old_terminal) == terminal_hashes[relative], f'Original terminal differs: {name}')
        terminal = full.read(old_terminal)
        require(terminal['position'] == position and math.isfinite(terminal['elapsed_seconds'])
                and terminal['elapsed_seconds'] >= 0
                and datetime.fromisoformat(terminal['completed_at']).utcoffset() is not None,
                f'Original completion metadata is invalid: {name}')
        if name in historical_cases:
            transition_id, generation_identity, historical = historical_cases[name]
            require(terminal_hashes[relative] == historical['new_terminal_sha256']
                    and terminal['audit_sha256'] == historical['new_audit_sha256']
                    and terminal['prediction_sha256'] == historical['prediction_sha256_unchanged']
                    and terminal['generation_identity_sha256'] == generation_identity
                    and terminal['transition_id'] == transition_id, f'Earlier case provenance differs: {name}')
        else:
            require(terminal.get('generation_identity_sha256', OLD_IDENTITY) == OLD_IDENTITY,
                    f'Unexpected generation identity: {name}')
        folder = run / relative.rsplit('/', 1)[0]
        predictions.append(full.verify_terminal(folder, terminal, record, OLD_IDENTITY))
        audited = full.read(folder / 'audit.json')
        inventory = audited['artifacts_sha256']
        require(full.digest(inventory) == audited['artifacts_digest_sha256'], f'Audit inventory digest differs: {name}')
        snapshot_path = Path(record['source_path']).resolve().parent / 'snapshot.json'
        require(sha256_file(snapshot_path) == audited['snapshot_manifest_sha256'], f'Snapshot manifest differs: {name}')
        sample_folders = [folder / f'sample_{index:02d}' for index in (0, 1)]
        required = [folder / key for key in ('input.json', 'source_graph.json', 'prediction.json')]
        required.append(run / 'indexes/graph' / (name + '.pkl'))
        for sample in sample_folders:
            required.append(sample / 'trajectory.json')
            required.extend(path for path in sample.rglob('*') if path.is_file())
        require(all(path.relative_to(run).as_posix() in inventory for path in required),
                f'Audit inventory does not cover all canonical evidence: {name}')
        for relative_path, expected in inventory.items():
            require(evidence.setdefault(relative_path, expected) == expected, f'Conflicting audits: {relative_path}')
        evidence[(folder / 'audit.json').relative_to(run).as_posix()] = terminal['audit_sha256']
        # Interrupted attempts and earlier logs remain in place too.
        metadata = {folder / 'terminal.json', folder / '.terminal.json.prefetch-tmp'}
        for path in folder.rglob('*'):
            path_key = path.relative_to(run).as_posix()
            if path.is_file() and path not in metadata and path_key not in evidence:
                evidence[path_key] = sha256_file(checked_path(run, path_key))
        terminals.append((relative, terminal))
    for relative, expected in historical_artifacts.items():
        require(evidence.get(relative) == expected, f'Earlier generation evidence differs: {relative}')
    return predictions, evidence, terminals


def archive_live(run, original_dir, files):
    for relative in files:
        live = run / relative
        original = original_dir / relative
        data = live.read_bytes()
        if not original.exists():
            install(original, data)
        require(original.read_bytes() == data, f'Existing original archive differs: {relative}')


def stage_transition(project, run, maintenance, expected_completed):
    original_dir = maintenance / 'original_artifacts/run'
    staged = maintenance / 'staged'
    original = full.read(run / MANIFEST)
    updated = new_manifest(project, maintenance, original)
    records = full.core.read_jsonl(project / original['config']['records'])
    completed = case_boundary(run, records, expected_completed)
    records_done = records[:completed]
    terminal_paths = [f"cases/{record['instance_id']}/terminal.json" for record in records_done]
    files = [*terminal_paths, *CHECKPOINTS, MANIFEST]
    archive_live(run, original_dir, files)
    original_hashes = {relative: sha256_file(original_dir / relative) for relative in files}
    historical_cases, historical_artifacts, transitions = prior_provenance(run, original, original_hashes[MANIFEST])
    predictions, evidence, terminals = verify_evidence(run, records_done, original_dir, original_hashes,
                                                        historical_cases, historical_artifacts)
    for relative, terminal in terminals:
        terminal['identity_sha256'] = updated['identity_sha256']
        terminal.setdefault('generation_identity_sha256', OLD_IDENTITY)
        terminal.setdefault('transition_id', ID)
        install_json(staged / relative, terminal)
    full.checkpoint(staged, records, predictions, updated['identity_sha256'], stopped_error='Prefetch transition complete; ready to resume')
    for relative in CHECKPOINTS:
        with (staged / relative).open('rb') as handle:
            os.fsync(handle.fileno())
    install_json(staged / MANIFEST, updated)
    staged_hashes = {relative: sha256_file(staged / relative) for relative in files}
    journal = {
        'id': ID, 'kind': 'offline-graph-prefetch', 'scope': SCOPE, 'prepared_at': full.now(),
        'old_identity_sha256': OLD_IDENTITY, 'new_identity_sha256': updated['identity_sha256'],
        'old_manifest_sha256': original_hashes[MANIFEST], 'new_manifest_sha256': staged_hashes[MANIFEST],
        'implementation_changes': {relative: {'old': original['implementation_sha256'].get(relative),
                                               'new': updated['implementation_sha256'][relative]}
                                   for relative in (RUNNER, PREFETCH)},
        'model_calls': 0, 'generation_settings_unchanged': True, 'generation_artifacts_unchanged': True,
        'completed': completed, 'pending': len(records) - completed,
        'successful_cases': sum(prediction['status'] == 'ok' for prediction in predictions),
        'failed_cases': sum(prediction['status'] == 'failed' for prediction in predictions),
        'next_instance_id': records[completed]['instance_id'], 'prior_transitions_sha256': transitions,
        'generation_artifacts_sha256': evidence, 'original_sha256': original_hashes,
        'staged_sha256': staged_hashes, 'migration_script_sha256': sha256_file(Path(__file__)),
    }
    install_json(maintenance / 'journal.json', journal)
    return journal


def publish(run, maintenance, journal):
    originals = maintenance / 'original_artifacts/run'
    staged = maintenance / 'staged'
    old, new = journal['original_sha256'], journal['staged_sha256']
    require(set(old) == set(new) and MANIFEST in new, 'Journal replacement file sets differ')
    for relative, expected in new.items():
        require(sha256_file(checked_path(staged, relative)) == expected, f'Staged file changed: {relative}')
        require(sha256_file(checked_path(originals, relative)) == old[relative], f'Original file changed: {relative}')
        require(file_hash(checked_path(run, relative)) in (old[relative], expected),
                f'Active file is neither the original nor the staged file: {relative}')
    for relative in [*(key for key in new if key != MANIFEST), MANIFEST]:
        if file_hash(run / relative) != new[relative]:
            install(run / relative, (staged / relative).read_bytes())
    install_json(maintenance / 'transition.json', {**journal, 'applied_at': full.now()})


def migrate(project, run, expected_completed=None):
    run = run.resolve()
    maintenance = run.parent / 'maintenance' / ID
    with (run.parent / '.controller.lock').open('a') as controller_lock, (run / '.run.lock').open('a') as run_lock:
        for lock in (controller_lock, run_lock):
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Stop the controller and runner at a case boundary before migration') from None
        marker = maintenance / 'transition.json'
        journal_path = maintenance / 'journal.json'
        if marker.exists():
            committed = full.read(marker)
            require({key: value for key, value in committed.items() if key != 'applied_at'} == full.read(journal_path)
                    and sha256_file(run / MANIFEST) == committed['new_manifest_sha256'],
                    'Committed transition marker or active manifest differs')
            require(expected_completed in (None, committed['completed']), 'Completed transition was made at a different boundary')
            return committed
        if journal_path.exists():
            journal = full.read(journal_path)
            require(journal['id'] == ID and journal['old_identity_sha256'] == OLD_IDENTITY
                    and journal['migration_script_sha256'] == sha256_file(Path(__file__)), 'Prepared journal identity differs')
            original_dir = maintenance / 'original_artifacts/run'
            original = full.read(original_dir / MANIFEST)
            updated = new_manifest(project, maintenance, original)
            require(updated == full.read(maintenance / 'staged' / MANIFEST)
                    and updated['identity_sha256'] == journal['new_identity_sha256'], 'Staged implementation identity differs')
            records = full.core.read_jsonl(project / original['config']['records'])
            completed = case_boundary(run, records, journal['completed'])
            require(expected_completed in (None, completed), f'Expected {expected_completed} completed cases, found {completed}')
            cases, prior_evidence, transitions = prior_provenance(run, original, journal['old_manifest_sha256'])
            _, evidence, _ = verify_evidence(run, records[:completed], original_dir, journal['original_sha256'], cases, prior_evidence)
            require(evidence == journal['generation_artifacts_sha256'] and transitions == journal['prior_transitions_sha256'],
                    'Generation or provenance evidence changed after staging')
        else:
            journal = stage_transition(project, run, maintenance, expected_completed)
        publish(run, maintenance, journal)
        return full.read(marker)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected-completed', type=int, help='Require this exact number of committed cases')
    args = parser.parse_args()
    try:
        transition = migrate(PROJECT, RUN, args.expected_completed)
    except (OSError, ValueError, KeyError, full.InfrastructureError) as error:
        parser.exit(1, f'Prefetch transition refused: {error}\n')
    print(json.dumps({key: transition[key] for key in (
        'id', 'old_identity_sha256', 'new_identity_sha256', 'completed', 'pending', 'next_instance_id', 'model_calls',
    )}, indent=2))


if __name__ == '__main__':
    main()
