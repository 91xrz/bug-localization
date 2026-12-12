"""One-time, evidence-preserving repair of the LocAgent test-file audit.

Only the independent auditor implementation changes. All generation inputs,
weights, requests, responses, tools and predictions retain their original
bytes. Historical manifests and terminals remain in the maintenance archive.
This script never creates a model client, runs graph construction or generates.
"""
import copy
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import shutil
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(PROJECT / 'src'), str(PROJECT / 'scripts/analysis')]
from bug_localization import locagent_full as full
import audit_locagent_full as audit

RUN = PROJECT / 'results/locagent/20261211_full_swe/run'
TRANSITION_ID = '20261211-test-file-audit'
MAINTENANCE = RUN.parent / 'maintenance' / TRANSITION_ID
OLD_IDENTITY = '50299a7eedb0fa86ba770f7597c958ad117574d164d193769ca5709a2633288b'
AUDITOR = 'scripts/analysis/audit_locagent_full.py'
OLD_AUDITOR_SHA = '1ded5065d5c229738bfa81a2431816d412fa26c7e48fa5603e8350b53a3fc356'
NEW_AUDITOR_SHA = 'd40b816acc11ef156baf7fa9bd0bb2edfdb97ebd5891d5ddc1eef355988c6d08'


def require(value, message):
    if not value:
        raise ValueError(message)


def snapshots(paths, root):
    return {p.relative_to(root).as_posix(): audit.sha256(p) for p in sorted(paths)}


def main():
    # A stopped controller and runner cannot race metadata validation/commit.
    controller_lock = (RUN.parent / '.controller.lock').open('a')
    run_lock = (RUN / '.run.lock').open('a')
    fcntl.flock(controller_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    manifest = full.read(RUN / 'manifest.json')
    require(manifest['identity_sha256'] == OLD_IDENTITY == full.digest(manifest['identity']),
            'Migration only applies to the original stopped run')
    require(not (MAINTENANCE / 'transition.json').exists(), 'Transition already committed; do not apply twice')
    original_manifest_path = MAINTENANCE / 'original_artifacts/run/manifest.json'
    require(audit.sha256(original_manifest_path) == audit.sha256(RUN / 'manifest.json'), 'Original manifest archive differs')
    require(manifest['implementation_sha256'][AUDITOR] == OLD_AUDITOR_SHA
            and audit.sha256(PROJECT / AUDITOR) == NEW_AUDITOR_SHA, 'Unexpected audit revision')
    for name, expected in manifest['implementation_sha256'].items():
        require(audit.sha256(MAINTENANCE / 'original_code' / name) == expected, 'Original source archive differs: ' + name)
        if name != AUDITOR:
            require(audit.sha256(PROJECT / name) == expected, 'A generation implementation changed: ' + name)
    config = manifest['config']
    require(full.digest(config) == manifest['config_sha256'], 'Configuration changed')
    require(audit.sha256(PROJECT / config['records']) == manifest['records_sha256'], 'Input records changed')
    require(audit.sha256(PROJECT / config['data_manifest']) == manifest['data_manifest_sha256'], 'Data manifest changed')
    records = audit.read_jsonl(PROJECT / config['records'])
    cases = [RUN / 'cases' / record['instance_id'] for record in records[:22]]
    require(len(list(RUN.glob('cases/*/terminal.json'))) == 21, 'Expected exactly 21 old terminals')
    require(records[21]['instance_id'] == 'astropy__astropy-13390', 'Pending case differs')
    require(not (cases[21] / 'terminal.json').exists(), 'Pending case already committed')
    evidence_files = [p for case in cases for p in case.rglob('*')
                      if p.is_file() and p.name not in {'terminal.json', 'audit.json'}]
    evidence_files += [RUN / 'indexes/graph' / (r['instance_id'] + '.pkl') for r in records[:22]]
    evidence = snapshots(evidence_files, RUN)
    for relative, expected in full.read(MAINTENANCE / 'before.json')['raw_artifacts_sha256'].items():
        require(evidence.get(relative) == expected, 'Original response/prediction changed: ' + relative)
    # Old terminal hashes and the full old independent evidence inventory must
    # validate before the corrected auditor is allowed to revalidate anything.
    for record, case in zip(records[:21], cases):
        full.verify_terminal(case, full.read(case / 'terminal.json'), record, OLD_IDENTITY)
    original_prediction_hashes = {r['instance_id']: audit.sha256(case / 'prediction.json')
                                 for r, case in zip(records[:22], cases)}
    updated = copy.deepcopy(manifest)
    updated['identity']['implementation_sha256'][AUDITOR] = NEW_AUDITOR_SHA
    updated['implementation_sha256'][AUDITOR] = NEW_AUDITOR_SHA
    updated['identity_sha256'] = full.digest(updated['identity'])
    updated['generation_identity_sha256_before_transition'] = OLD_IDENTITY
    updated['implementation_transitions'] = [{
        'id': TRANSITION_ID,
        'manifest': '../maintenance/' + TRANSITION_ID + '/transition.json',
        'scope': 'Independent audit test-file candidate filtering only; no inference or prediction changes',
    }]
    protocol = audit.author_protocol(PROJECT / config['author_checkout'])
    staged = MAINTENANCE / 'staged'
    stage_records = []
    predictions = []
    for position, (record, case) in enumerate(zip(records[:22], cases), 1):
        prediction = full.read(case / 'prediction.json')
        checked = audit.audit_case(RUN, record, prediction, config, manifest['model']['model_alias'], protocol)
        old_audit = full.read(case / 'audit.json') if (case / 'audit.json').exists() else None
        if position <= 21:
            require(checked == old_audit, 'Earlier independent audit result changed: ' + record['instance_id'])
            terminal = full.read(case / 'terminal.json')
        else:
            duration = sum(full.read(case / f'sample_{sample:02d}' / 'trajectory.json')['elapsed_seconds'] for sample in (0, 1))
            terminal = {key: record[key] for key in ('instance_id', 'base_commit', 'dataset_row_index')}
            terminal.update(position=position, status=prediction['status'],
                            prediction_sha256=audit.sha256(case / 'prediction.json'),
                            elapsed_seconds=duration, completed_at=full.now(),
                            elapsed_seconds_scope='Sum of recorded trajectory durations; excludes indexing and offline revalidation',
                            completion_note='Offline commit of already-finished original trajectories after audit correction')
        terminal.update(identity_sha256=updated['identity_sha256'], generation_identity_sha256=OLD_IDENTITY,
                        transition_id=TRANSITION_ID)
        new_case = staged / 'cases' / record['instance_id']
        full.write_json(new_case / 'audit.json', checked)
        terminal['audit_sha256'] = audit.sha256(new_case / 'audit.json')
        full.write_json(new_case / 'terminal.json', terminal)
        stage_records.append({'instance_id': record['instance_id'], 'position': position,
            'old_terminal_sha256': audit.sha256(case / 'terminal.json') if (case / 'terminal.json').exists() else None,
            'old_audit_sha256': audit.sha256(case / 'audit.json') if (case / 'audit.json').exists() else None,
            'new_terminal_sha256': audit.sha256(new_case / 'terminal.json'),
            'new_audit_sha256': audit.sha256(new_case / 'audit.json'),
            'prediction_sha256_unchanged': original_prediction_hashes[record['instance_id']],
            'status': prediction['status'], 'independent_audit': 'passed'})
        predictions.append(prediction)
        print('Revalidated', position, record['instance_id'], flush=True)
    require(sum(p['status'] == 'ok' for p in predictions[:21]) == 13
            and sum(p['status'] == 'failed' for p in predictions[:21]) == 8, 'Prior outcome counts changed')
    require(predictions[21]['status'] == 'ok', 'Pending case is not the expected complete localization')
    require(snapshots(evidence_files, RUN) == evidence, 'Raw inference/graph evidence changed during revalidation')
    full.write_json(staged / 'manifest.json', updated)
    transition = {'id': TRANSITION_ID, 'kind': 'audit-only-revalidation',
        'reason': 'Graph contains test files but author RepoEntitySearcher excludes test paths from valid final localization candidates; independent auditor failed to mirror this',
        'applied_at': full.now(), 'old_identity_sha256': OLD_IDENTITY, 'new_identity_sha256': updated['identity_sha256'],
        'old_manifest_sha256': audit.sha256(RUN / 'manifest.json'), 'new_manifest_sha256': audit.sha256(staged / 'manifest.json'),
        'implementation_changes': {AUDITOR: {'old': OLD_AUDITOR_SHA, 'new': NEW_AUDITOR_SHA}},
        'generation_settings_unchanged': True, 'model_calls': 0, 'generation_artifacts_unchanged': True,
        'old_committed': 21, 'new_committed': 22, 'successful_cases': 14, 'failed_cases': 8,
        'case_revalidation': stage_records, 'generation_artifacts_sha256': evidence,
        'migration_script_sha256': audit.sha256(Path(__file__)),
        'tests_log': 'regression-tests.log', 'tests_log_sha256': audit.sha256(MAINTENANCE / 'regression-tests.log')}
    full.write_json(staged / 'transition.json', transition)
    # All validation has completed; publish sidecars, then active manifest,
    # then the transition marker. Originals above are preserved byte-for-byte.
    for record, case in zip(records[:22], cases):
        new_case = staged / 'cases' / record['instance_id']
        full.write_json(case / 'audit.json', full.read(new_case / 'audit.json'))
        full.write_json(case / 'terminal.json', full.read(new_case / 'terminal.json'))
    full.write_json(RUN / 'manifest.json', updated)
    full.write_json(MAINTENANCE / 'transition.json', transition)
    for record, case in zip(records[:22], cases):
        full.verify_terminal(case, full.read(case / 'terminal.json'), record, updated['identity_sha256'])
    require(snapshots(evidence_files, RUN) == evidence, 'Evidence changed during metadata commit')
    full.checkpoint(RUN, records, predictions, updated['identity_sha256'],
                    stopped_error='Audit-only repair complete; revalidated 22 cases, ready to resume from position 23')
    print(json.dumps({'transition': str(MAINTENANCE / 'transition.json'), 'new_identity_sha256': updated['identity_sha256'],
                      'completed': 22, 'pending': len(records)-22, 'model_calls': 0}, indent=2))
    run_lock.close()
    controller_lock.close()


if __name__ == '__main__':
    main()
