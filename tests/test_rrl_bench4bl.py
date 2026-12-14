import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
import urllib.error
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.batch import aggregate_results, write_json
from bug_localization.utils import digest
from bug_localization.bm25 import ranking_metrics
from bug_localization.rrl_bench4bl import (
    GuardedLocalChat, InfrastructureError, complete_case, evaluate, initialize,
    recover_records, select_full, subset_positions,
)
from bug_localization.snapshot import sha256_file


class RrlBench4blTests(unittest.TestCase):
    def test_full_selection_above_5000_rejects_a_changed_report_and_subset(self):
        rows = [{'repo_name': 'Bench4BL/Test', 'issue_id': index, 'before_fix_sha': 'abc',
                 'title': 'Bug', 'body': str(index), 'updated_files': "['src/Thing.java']"}
                for index in range(6001)]
        samples = [{'position': index + 1, 'dataset_row': index, 'repository': row['repo_name'],
                    'issue_id': index, 'before_fix_sha': 'abc',
                    'query_sha256': hashlib.sha256(json.dumps({'title': 'Bug', 'body': str(index)}, sort_keys=True).encode()).hexdigest(),
                    'labels_sha256': hashlib.sha256(row['updated_files'].encode()).hexdigest()}
                   for index, row in enumerate(rows)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = root / 'datasets/bench4bl_formatted/test/dataset_info.json'
            metadata.parent.mkdir(parents=True)
            metadata.write_text('{}')
            full = {'dataset_metadata_sha256': sha256_file(metadata), 'samples': samples,
                    'selection_sha256': digest(samples)}
            write_json(root / 'selection.json', full)
            config = {'selection_manifest': 'selection.json', 'expected_samples': 6001}
            base = {'dataset': 'bench4bl_formatted', 'split': 'test', 'query_fields': ['title', 'body']}
            with patch('datasets.load_from_disk', return_value={'test': rows}):
                self.assertEqual(len(select_full(root, config, base)[0]), 6001)
                rows[4000]['body'] = 'changed after freezing'
                with self.assertRaisesRegex(ValueError, 'report text or gold'):
                    select_full(root, config, base)
            smoke = [{**samples[-1], 'position': 1}]
            write_json(root / 'smoke.json', {**full, 'samples': smoke, 'selection_sha256': digest(smoke)})
            self.assertEqual(subset_positions(root / 'smoke.json', full), [6001])
            smoke[0]['labels_sha256'] = 'changed'
            write_json(root / 'smoke.json', {**full, 'samples': smoke, 'selection_sha256': digest(smoke)})
            with self.assertRaisesRegex(ValueError, 'identity'):
                subset_positions(root / 'smoke.json', full)

    def test_resume_skips_only_verified_terminal_cases_and_keeps_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            identity = {'position': 7, 'dataset_row': 6, 'repository': 'Bench4BL/Test',
                        'issue_id': 42, 'before_fix_sha': 'abc', 'query_sha256': 'q', 'labels_sha256': 'g'}
            report = {'repo_name': 'Bench4BL/Test', 'issue_id': 42, 'title': 'bug', 'body': 'description',
                      'updated_files': "['src/Thing.java']"}
            sample = {'identity': identity, 'report': report}
            case = folder / 'cases/00007'
            attempt = case / 'attempts/original'
            attempt.mkdir(parents=True)
            payload_path = attempt / 'result.json'
            inputs = attempt / 'inputs.json'
            write_json(inputs, {'candidates': [{'file_path': 'src/Thing.java'}]})
            metrics = ranking_metrics(['src/Thing.java'], ['src/Thing.java'], 10)
            record = {**identity, 'status': 'ok', 'metrics': metrics, 'missing_gold': [], 'elapsed_seconds': 1}
            payload = {**identity, 'ranking': ['src/Thing.java'], 'metrics': metrics,
                       'inputs_sha256': sha256_file(inputs)}
            write_json(payload_path, payload)
            self.assertEqual(recover_records(folder, [sample]), [])  # Crash before commit is still pending.
            complete_case(folder, case, record, payload_path)
            recovered = recover_records(folder, [sample])
            self.assertEqual(len(recovered), 1)
            summary = aggregate_results(recovered, 10, 9459)
            self.assertEqual((summary['selected_samples'], summary['pending_samples']), (9459, 9458))
            self.assertIsNone(summary['metrics'])
            payload['ranking'] = ['src/Wrong.java']
            write_json(payload_path, payload)
            with self.assertRaisesRegex(ValueError, 'checksum'):
                recover_records(folder, [sample])

    def test_restart_rejects_changed_protocol_and_transport_errors_escape_author_loops(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            initialize(folder, {'model': 'pinned'}, {'samples': []})
            initialize(folder, {'model': 'pinned'}, {'samples': []})
            with self.assertRaisesRegex(ValueError, 'resume identity'):
                initialize(folder, {'model': 'different'}, {'samples': []})
            config = json.loads((ROOT / 'configs/experiments/rrl_full_bench4bl_20261203.json').read_text())
            tokenizer = types.SimpleNamespace(apply_chat_template=lambda *a, **k: [1])
            chat = GuardedLocalChat(config, tokenizer, folder)
            with patch('urllib.request.urlopen', side_effect=urllib.error.URLError('server unavailable')):
                with self.assertRaises(InfrastructureError):
                    chat([{'role': 'user', 'content': 'bug report'}])
            self.assertFalse(issubclass(InfrastructureError, Exception))
            self.assertEqual(json.loads((folder / 'call_001.json').read_text())['status'], 'failed')

    def test_interrupted_full_run_resumes_pending_case_without_repeating_success(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            write_json(project / 'base.json', {'dataset': 'bench4bl_formatted', 'split': 'test',
                'query_fields': ['title', 'body'], 'source_provider': 'bench4bl_release'})
            config = {'base_config': 'base.json', 'runtime_variant': 'RRL test'}
            samples = [{'identity': {'position': number, 'dataset_row': number - 1,
                                    'repository': 'Bench4BL/Test', 'issue_id': number, 'before_fix_sha': 'abc'},
                        'report': {'repo_name': 'Bench4BL/Test', 'issue_id': number, 'before_fix_sha': 'abc',
                                   'title': 'bug', 'body': 'report', 'updated_files': "['src/Test.java']"}}
                       for number in (1, 2)]
            selection = {'samples': [sample['identity'] for sample in samples], 'selection_sha256': 'frozen'}
            author = types.SimpleNamespace(RunContext=lambda **kwargs: kwargs)
            docs = [{'file_path': 'src/Test.java', 'content': 'class Test {}', 'sha256': 'abc'}]
            workspace_identity = {'candidates': [{'file_path': 'src/Test.java', 'sha256': 'abc'}],
                                  'readme_sha256': None}
            result = {'ranking': ['src/Test.java']}
            with patch('bug_localization.rrl_bench4bl.verify_protocol', return_value=({}, {})), \
                    patch('bug_localization.rrl_bench4bl.select_full', return_value=(samples, selection)), \
                    patch('bug_localization.rrl_index.set_runtime', return_value={}), \
                    patch('bug_localization.rrl_bench4bl.rrl.load_author', return_value=(author, None, None, {})), \
                    patch('bug_localization.rrl_bench4bl.verify_server', return_value={}), \
                    patch('bug_localization.rrl_bench4bl.get_snapshot', return_value=(project, {})), \
                    patch('bug_localization.rrl_bench4bl.collect_files', return_value=(docs, [])), \
                    patch('bug_localization.rrl_bench4bl.prepare_workspace', return_value=(project, {}, workspace_identity)):
                with patch('bug_localization.rrl_bench4bl.rrl.run_agent', side_effect=[result, InfrastructureError('server stopped')]):
                    with self.assertRaises(InfrastructureError):
                        evaluate(project, config, project / 'run')
                summary = json.loads((project / 'run/summary.json').read_text())
                self.assertEqual((summary['selected_samples'], summary['successful_samples'], summary['pending_samples']), (2, 1, 1))
                self.assertFalse((project / 'run/cases/00002/completion.json').exists())
                with patch('bug_localization.rrl_bench4bl.rrl.run_agent', return_value=result) as resumed:
                    summary = evaluate(project, config, project / 'run')
                    self.assertEqual(resumed.call_count, 1)
                self.assertEqual((summary['status'], summary['successful_samples'], summary['pending_samples']), ('completed', 2, 0))
                self.assertEqual(len(list((project / 'run/cases/00002/attempts').iterdir())), 2)

    @unittest.skipUnless((ROOT / '.runtime/rrl-deps/pyserini').exists(), 'optional RRL runtime missing')
    def test_java_workspace_index_reuse_and_source_tamper_detection(self):
        code = '''
from pathlib import Path
import hashlib
import tempfile
from bug_localization.rrl_bench4bl import prepare_workspace
from bug_localization.rrl_index import search_index
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    source = root / 'source'
    source.mkdir()
    docs = [{'file_path': 'src/Cookie.java', 'content': 'class Cookie { String cookie; }', 'sha256': 'sourcehash'},
            {'file_path': 'src/Empty.java', 'content': '', 'sha256': 'emptyhash'}]
    snapshot = {'repository': 'Bench4BL/Test', 'commit': 'abc'}
    workspace, first, identity = prepare_workspace(Path.cwd(), root / 'run', source, snapshot, docs)
    assert search_index(workspace, 'cookie')[0] == ['src/Cookie.java']
    workspace2, second, _ = prepare_workspace(Path.cwd(), root / 'run', source, snapshot, docs)
    assert workspace2 == workspace and second['cache_hit']
    assert second['candidate_files'] == 2 and second['indexed_files'] == 1
    (workspace / 'src/Cookie.java').write_text('tampered')
    try:
        prepare_workspace(Path.cwd(), root / 'run', source, snapshot, docs)
    except ValueError as error:
        assert 'cached source content changed' in str(error)
    else:
        raise AssertionError('tampered source accepted')
'''
        import os
        completed = subprocess.run([sys.executable, '-c', code], cwd=ROOT,
            env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')}, capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == '__main__':
    unittest.main()
