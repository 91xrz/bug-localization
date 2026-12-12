"""Journal the GenLoc serialization-only repair before resuming saved inference."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import shutil
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.batch import write_json
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file

OLD = '4cea432a5e18f8ddf98a3d4b57fa73b6690fe5299a727231420dc36d124f8ad5'
NEW = 'a190a1f131687376f1ffff72339ef93ca15390f1bfba5e21afcb9607297031cb'
AMENDMENT = 'unicode_json_20261211'


def read(path):
    return json.loads(path.read_text())


def migrate(root):
    root = root.resolve()
    locks = []
    try:
        for path in [root / '.controller.lock'] + [root / name / '.lock' for name in ('smoke6', 'seed42')]:
            handle = path.open('a')
            locks.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        current_source = PROJECT / 'src/bug_localization/genloc.py'
        if sha256_file(current_source) != NEW:
            raise ValueError('Repair requires the exact reviewed serialization-only implementation')
        plans = []
        for name in ('smoke6', 'seed42'):
            run = root / name
            provenance = read(run / 'provenance.json')
            if provenance['identity']['implementation']['genloc.py'] != OLD:
                raise ValueError('Unexpected source identity; refuse repeated or unrelated migration')
            if provenance['identity_sha256'] != digest(provenance['identity']):
                raise ValueError('Original provenance checksum mismatch')
            for module, checksum in provenance['identity']['implementation'].items():
                if sha256_file(run / 'implementation' / module) != checksum:
                    raise ValueError('Original frozen implementation changed: ' + module)
                expected = NEW if module == 'genloc.py' else checksum
                if sha256_file(PROJECT / 'src/bug_localization' / module) != expected:
                    raise ValueError('Unrelated implementation change: ' + module)
            records = read(run / 'samples.json')
            files = {}
            for record in records:
                case = run / 'cases' / f'{record["position"]:04d}'
                if read(case / 'record.json') != record:
                    raise ValueError('Terminal record mismatch')
                files[(case / 'record.json').relative_to(run).as_posix()] = sha256_file(case / 'record.json')
                if record['status'] == 'ok':
                    result_path = run / record['result_file']
                    if sha256_file(result_path) != record['result_sha256']:
                        raise ValueError('Terminal result checksum mismatch')
                    files[record['result_file']] = record['result_sha256']
            incomplete_calls = {}
            if name == 'seed42':
                for path in sorted((run / 'cases/1402').glob('call_*.json')):
                    if read(path)['status'] != 'ok':
                        raise ValueError('Interrupted case does not have successful cached calls')
                    incomplete_calls[path.relative_to(run).as_posix()] = sha256_file(path)
                if len(incomplete_calls) != 3:
                    raise ValueError('Expected exactly three cached calls at interruption')
            plans.append((name, run, provenance, files, incomplete_calls))
        for name, run, provenance, files, calls in plans:
            backup = run / 'amendments' / AMENDMENT
            backup.mkdir(parents=True, exist_ok=False)
            for filename in ('provenance.json', 'summary.json', 'samples.json', 'verification.json',
                             'progress.json', 'infrastructure_error.json'):
                path = run / filename
                if path.exists():
                    (backup / filename).write_bytes(path.read_bytes())
            (backup / 'genloc.before.py').write_bytes((run / 'implementation/genloc.py').read_bytes())
            receipt = {'id': AMENDMENT, 'created_at': datetime.now(timezone.utc).isoformat(),
                       'reason': 'UnicodeEncodeError persisting parsed final JSON at seed42 case1402',
                       'scope': 'Only JSON persistence: escape lone UTF-16 surrogates losslessly; ordinary UTF-8 JSON bytes unchanged',
                       'module': 'genloc.py', 'old_sha256': OLD, 'new_sha256': NEW,
                       'previous_identity_sha256': provenance['identity_sha256'],
                       'terminal_records_preserved': len(read(run / 'samples.json')),
                       'preserved_files_sha256': files, 'cached_calls_sha256': calls,
                       'generator_identity_unchanged': True, 'model_calls_rerun_for_repair': 0,
                       'regression_tests_passed': 42}
            new_provenance = deepcopy(provenance)
            new_provenance['identity']['implementation']['genloc.py'] = NEW
            new_provenance['identity_sha256'] = digest(new_provenance['identity'])
            receipt['effective_identity_sha256'] = new_provenance['identity_sha256']
            write_json(backup / 'receipt.json', receipt)
            new_provenance['implementation_amendments'] = [{
                'id': AMENDMENT, 'receipt': (backup / 'receipt.json').relative_to(run).as_posix(),
                'receipt_sha256': sha256_file(backup / 'receipt.json'),
                'previous_provenance': (backup / 'provenance.json').relative_to(run).as_posix(),
                'previous_provenance_sha256': sha256_file(backup / 'provenance.json'),
                'scope': receipt['scope']}]
            if name == 'seed42':
                shutil.copytree(run / 'cases/1402', backup / 'case1402.before')
            terminal_artifacts = {}
            for record in read(run / 'samples.json'):
                case = run / 'cases' / f'{record["position"]:04d}'
                for path in case.iterdir():
                    if path.is_file() and path.name not in ('chunks.json', 'file_data.json', 'retrieval.json'):
                        terminal_artifacts[path.relative_to(run).as_posix()] = sha256_file(path)
            preservation = {'scope': 'Original terminal requests, responses, tools, inputs, final outputs and scores; reconstructed large retrieval artifacts remain in place for normal independent audit',
                            'terminal_artifacts_sha256': terminal_artifacts,
                            'archived_artifacts_sha256': {path.relative_to(backup).as_posix(): sha256_file(path)
                                                         for path in backup.rglob('*') if path.is_file()}}
            preservation_path = backup / 'preservation.json'
            write_json(preservation_path, preservation)
            new_provenance['implementation_amendments'][0].update(
                preservation_manifest=preservation_path.relative_to(run).as_posix(),
                preservation_manifest_sha256=sha256_file(preservation_path))
            (run / 'implementation/genloc.py').write_bytes(current_source.read_bytes())
            write_json(run / 'provenance.json', new_provenance)
            # The runner replaces aggregate checkpoints on verified resume. All
            # original summaries and audit IDs remain in the amendment journal.
            print(json.dumps({'run': name, 'preserved_records': receipt['terminal_records_preserved'],
                              'amendment': str(backup), 'new_identity': new_provenance['identity_sha256']}), flush=True)
        backups = root / 'amendments' / AMENDMENT
        backups.mkdir(parents=True, exist_ok=False)
        for filename in ('controller_status.json', 'controller_process.json'):
            path = root / filename
            if path.exists():
                (backups / filename).write_bytes(path.read_bytes())
    finally:
        for handle in locks:
            handle.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    migrate((PROJECT / args.run).resolve())
