import json
import io
import logging
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import urllib.error

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / name) for name in ('.runtime/igsil-deps', '.runtime/rrl-deps', 'src')]
from bug_localization.igsil_ghrb import (
    java_localizer, java_structure, load_author, model_factory, parse_java_top5,
    read_completed, show_java_structure, summarize,
    JavaDecoder, MethodFailure, run, load_selection,
)
from bug_localization.bm25 import ranking_metrics, prepare_report
from bug_localization.embeddings import digest
from bug_localization.snapshot import sha256_file


class GhrbIgsilTests(unittest.TestCase):
    def test_saved_result_preserves_provenance_missing_gold_and_resume(self):
        config = json.loads((PROJECT / 'configs/experiments/igsil_full_ghrb_20261203.json').read_text())
        entry = {'position': 1, 'dataset_row': 0, 'repository': 'google/gson',
                 'issue_id': 'google_gson-2060', 'before_fix_sha': 'a' * 40}
        row = {'repo_name': entry['repository'], 'issue_id': entry['issue_id'], 'before_fix_sha': entry['before_fix_sha'],
               'title': 'Title', 'body': 'Title\nOriginal report', 'updated_files': "['src/A.java', 'new/B.java', 'config.xml']"}
        selected = [{'dataset_row': 0, 'report': row}]
        selection = {'samples': [entry], 'selection_sha256': 'test-only'}
        documents = [{'file_path': 'src/A.java', 'content': 'class A {}', 'sha256': 'test-only'}]
        provenance = {'source_revision_role': 'GHRB buggy_commit without test patch', 'canonical_repository': 'google/gson'}
        preprocess = types.SimpleNamespace(extract_structure=lambda s: ([('src/A.java', [])], [], []))
        localizer = lambda *a, **kw: types.SimpleNamespace(file_localize_with_g=lambda: (['src/A.java'], {}, {}))
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory) / 'run'
            with patch('bug_localization.igsil_ghrb.load_selection', return_value=(selected, selection)), \
                 patch('bug_localization.igsil_ghrb.load_author', return_value=(None, preprocess)), \
                 patch('bug_localization.igsil_ghrb.validate_service', return_value=({}, 'model')), \
                 patch('transformers.AutoTokenizer.from_pretrained', return_value=object()), \
                 patch('bug_localization.igsil_ghrb.get_snapshot', return_value=(Path(directory), {'source_provenance': provenance})) as snapshot, \
                 patch('bug_localization.igsil_ghrb.collect_files', return_value=(documents, [])), \
                 patch('bug_localization.igsil_ghrb.java_localizer', return_value=localizer) as localization:
                _, summary = run(PROJECT, config, folder, selection_manifest='test-only-smoke.json')
                _, resumed = run(PROJECT, config, folder, selection_manifest='test-only-smoke.json')
                self.assertEqual(summary, resumed)
                self.assertEqual(snapshot.call_count, 1)
                self.assertEqual(localization.call_count, 1)
            result = json.loads((folder / 'cases/00001/attempt_001/result.json').read_text())
            saved_inputs = json.loads((folder / 'cases/00001/attempt_001/input.json').read_text())
            self.assertEqual(saved_inputs['query'], result['query'])
            self.assertEqual(saved_inputs['gold_files'], result['gold_files'])
            self.assertEqual(saved_inputs['candidate_files'], result['candidate_files'])
            self.assertEqual(saved_inputs['source_provenance'], provenance)
            self.assertEqual(result['query'], row['body'])
            self.assertEqual(result['source_provenance'], provenance)
            self.assertEqual(result['missing_gold'], ['config.xml', 'new/B.java'])
            self.assertEqual(result['metrics']['gold_files'], 3)
            self.assertEqual(result['ranking'], ['src/A.java'])
            self.assertEqual(summary['attempted_samples'], 1)
            self.assertEqual(summary['successful_samples'], 1)
            self.assertEqual(summary['pending_samples'], 0)

    def test_query_uses_formatted_body_once_and_keeps_missing_labels(self):
        config = json.loads((PROJECT / 'configs/retrieval/ghrb/bm25.json').read_text())
        row = {'repo_name': 'google/gson', 'issue_id': 'google_gson-2060', 'title': 'Title',
               'body': 'Title\nOriginal description', 'updated_files': "['src/A.java', 'new/B.java', 'config.xml']"}
        _, gold, query = prepare_report(row, config)
        self.assertEqual(query, 'Title\nOriginal description')
        self.assertEqual(gold, ['src/A.java', 'new/B.java', 'config.xml'])

    def test_full_selection_requires_all_reports_and_smoke_still_checks_queries(self):
        import hashlib
        rows = [{'repo_name': 'google/gson', 'issue_id': f'gson-{n}', 'before_fix_sha': 'a' * 40,
                 'title': 'Title', 'body': 'Title\nDescription', 'updated_files': "['src/A.java']"} for n in range(2)]
        base = {'dataset': 'ghrb_formatted', 'split': 'test', 'query_fields': ['body']}
        entries = [{'position': n + 1, 'dataset_row': n, 'repository': row['repo_name'],
                    'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha'],
                    'query_sha256': hashlib.sha256(json.dumps({'body': row['body']}, sort_keys=True).encode()).hexdigest(),
                    'labels_sha256': hashlib.sha256(str(row['updated_files']).encode()).hexdigest()}
                   for n, row in enumerate(rows)]
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            metadata = project / 'datasets/ghrb_formatted/test/dataset_info.json'
            metadata.parent.mkdir(parents=True)
            metadata.write_text('{}')
            config = {'selection_manifest': 'selection.json', 'expected_reports': 2}
            selection = {'samples': entries, 'dataset_metadata_sha256': sha256_file(metadata),
                         'selection_sha256': digest(entries)}
            (project / 'selection.json').write_text(json.dumps(selection))
            with patch('datasets.load_from_disk', return_value={'test': rows}):
                self.assertEqual(len(load_selection(project, config, base)[0]), 2)
                selection['samples'] = entries[:1]
                selection['selection_sha256'] = digest(selection['samples'])
                (project / 'selection.json').write_text(json.dumps(selection))
                with self.assertRaisesRegex(ValueError, 'complete GHRB'):
                    load_selection(project, config, base)
                self.assertEqual(len(load_selection(project, config, base, allow_smoke=True)[0]), 1)
                selection['samples'][0]['query_sha256'] = 'tampered'
                selection['selection_sha256'] = digest(selection['samples'])
                (project / 'selection.json').write_text(json.dumps(selection))
                with self.assertRaisesRegex(ValueError, 'query/labels'):
                    load_selection(project, config, base, allow_smoke=True)

    def test_decoder_distinguishes_context_and_truncation_from_infrastructure(self):
        tokenizer = types.SimpleNamespace(apply_chat_template=lambda *a, **kw: [1])
        with tempfile.TemporaryDirectory() as directory:
            decoder = JavaDecoder(endpoint='http://127.0.0.1:8098/v1', alias='test', tokenizer=tokenizer,
                                  folder=Path(directory), temperature=0, max_tokens=2048)
            for code, body in ((503, b'service unavailable'), (400, b'invalid request'), (429, b'too many requests')):
                with self.subTest(code=code), patch('urllib.request.urlopen', side_effect=urllib.error.HTTPError(
                        'http://localhost', code, 'error', {}, io.BytesIO(body))):
                    with self.assertRaises(urllib.error.HTTPError):
                        decoder.codegen('report')
            with patch('urllib.request.urlopen', side_effect=urllib.error.HTTPError(
                    'http://localhost', 400, 'error', {}, io.BytesIO(b'request exceeds the available context size'))):
                with self.assertRaises(MethodFailure):
                    decoder.codegen('report')
            with patch('urllib.request.urlopen', side_effect=urllib.error.URLError('connection refused')):
                with self.assertRaises(urllib.error.URLError):
                    decoder.codegen('report')
            reply = {'choices': [{'finish_reason': 'length', 'message': {'content': 'incomplete'}}]}
            with patch('urllib.request.urlopen', return_value=io.StringIO(json.dumps(reply))):
                with self.assertRaisesRegex(MethodFailure, 'output token limit'):
                    decoder.codegen('report')
            tokenizer.apply_chat_template = lambda *a, **kw: [1] * 32768
            with self.assertRaisesRegex(MethodFailure, 'context'):
                decoder.codegen('report')

    def test_infrastructure_stops_with_pending_and_no_completed_record(self):
        config = json.loads((PROJECT / 'configs/experiments/igsil_full_ghrb_20261203.json').read_text())
        entry = {'position': 1, 'dataset_row': 0, 'repository': 'google/gson',
                 'issue_id': 96, 'before_fix_sha': 'a' * 40}
        row = {'repo_name': entry['repository'], 'issue_id': 96, 'before_fix_sha': entry['before_fix_sha'],
               'title': 'Example', 'body': 'Report', 'updated_files': "['src/A.java']"}
        selected = [{'dataset_row': 0, 'report': row}]
        selection = {'samples': [entry], 'selection_sha256': 'test-only'}
        documents = [{'file_path': 'src/A.java', 'content': 'class A {}', 'sha256': 'test-only'}]
        preprocess = types.SimpleNamespace(extract_structure=lambda s: ([('src/A.java', [])], [], []))
        faults = [('get_snapshot', ValueError('source checksum changed')),
                  ('collect_files', OSError('source unavailable')),
                  ('java_structure', ValueError('structure invalid')),
                  ('java_localizer', urllib.error.URLError('connection refused')),
                  ('java_localizer', urllib.error.HTTPError('local', 503, 'unavailable', {}, io.BytesIO(b'')))]
        for target, error in faults:
            with self.subTest(target=target, error=type(error).__name__), tempfile.TemporaryDirectory() as directory:
                folder = Path(directory) / 'run'
                with patch('bug_localization.igsil_ghrb.load_selection', return_value=(selected, selection)), \
                     patch('bug_localization.igsil_ghrb.load_author', return_value=(None, preprocess)), \
                     patch('bug_localization.igsil_ghrb.validate_service', return_value=({}, 'model')), \
                     patch('transformers.AutoTokenizer.from_pretrained', return_value=object()), \
                     patch('bug_localization.igsil_ghrb.get_snapshot', return_value=(Path(directory), {'source_provenance': {}})), \
                     patch('bug_localization.igsil_ghrb.collect_files', return_value=(documents, [])), \
                     patch('bug_localization.igsil_ghrb.' + target, side_effect=error):
                    with self.assertRaises(type(error)):
                        run(PROJECT, config, folder, selection_manifest='test-only-smoke.json')
                self.assertFalse((folder / 'cases/00001/completed.json').exists())
                self.assertTrue((folder / 'cases/00001/attempt_001/infrastructure_error.json').exists())
                summary = json.loads((folder / 'summary.json').read_text())
                self.assertEqual(summary['attempted_samples'], 0)
                self.assertEqual(summary['failed_samples'], 0)
                self.assertEqual(summary['pending_samples'], 1)
                self.assertIsNone(summary['metrics'])

    def test_import_graph_ignores_comments_and_strings_but_keeps_static_multiline_imports(self):
        source = ('/* import fake.Bad; */\n  import static example.Tools.\n run;\n'
                  'import example.Other;\nclass A { String s = "import fake.Other;"; }\n')
        structure, imports = java_structure([
            {'file_path': 'src.v1/main/A.java', 'content': source},
            {'file_path': 'tests/A.java', 'content': 'class A {}'},
        ])
        self.assertEqual(imports['src.v1/main/A.java'], ['import static example.Tools.\n run;', 'import example.Other;'])
        self.assertEqual(imports['tests/A.java'], [])
        self.assertIn('src.v1/\n    main/\n        A.java', show_java_structure(structure))
        self.assertIn('tests/\n    A.java', show_java_structure(structure))
        self.assertEqual(structure['src.v1']['main']['A.java']['text'], source.splitlines())

    def test_java_answer_parser_preserves_order_without_inventing_tail(self):
        self.assertEqual(parse_java_top5('```\nsrc/B.java\nsrc/A.java\n```'), ['src/B.java', 'src/A.java'])
        self.assertEqual(parse_java_top5('```\nsrc/B.java'), [])
        self.assertEqual(parse_java_top5('```\nwrong.py\n```'), [])

    def test_completed_resume_checks_identity_and_call_checksums(self):
        identity = {'position': 1, 'dataset_row': 0, 'repository': 'google/gson',
                    'issue_id': 96, 'before_fix_sha': 'a' * 40}
        with tempfile.TemporaryDirectory() as directory:
            case = Path(directory)
            self.assertIsNone(read_completed(case, identity))
            call = case / 'call.json'
            call.write_text('{"response": "original"}')
            complete = {'record': {**identity, 'status': 'failed'}, 'files_sha256': {'call.json': sha256_file(call)}}
            (case / 'completed.json').write_text(json.dumps(complete))
            self.assertEqual(read_completed(case, identity)['status'], 'failed')
            with self.assertRaisesRegex(ValueError, 'identity'):
                read_completed(case, {**identity, 'issue_id': 97})
            call.write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                read_completed(case, identity)

    def test_failed_reports_stay_in_denominator_at_both_cutoffs(self):
        record = {'position': 1, 'repository': 'r', 'issue_id': 1, 'status': 'ok', 'missing_gold': [],
                  'metrics': ranking_metrics(['a.java'], ['a.java'], 10),
                  'metrics_at_5': ranking_metrics(['a.java'], ['a.java'], 5)}
        failed = {'position': 2, 'repository': 'r', 'issue_id': 2, 'status': 'failed', 'error_type': 'ValueError', 'error': 'bad'}
        with tempfile.TemporaryDirectory() as directory:
            result = summarize(Path(directory), [record], 2, {})
            self.assertIsNone(result['metrics_at_5'])
            self.assertIsNone(result['metrics'])
            result = summarize(Path(directory), [record, failed], 2, {})
            self.assertEqual(result['metrics_at_5']['average_precision_at_k'], 0.5)
            self.assertEqual(result['metrics']['MAP@10'], 0.5)
            self.assertEqual(result['failed_samples'], 1)

    @unittest.skipUnless((PROJECT / '.runtime/external-baselines/igsil').is_dir(), 'author checkout unavailable')
    def test_real_author_file_flow_retrieves_java_imports_and_reflects_without_editing_author(self):
        author, preprocess = load_author(PROJECT, {'author_checkout': '.runtime/external-baselines/igsil'})
        original_show = author.show_project_structure
        original_prompt = author.file_summary
        structure, imports = java_structure([
            {'file_path': 'src/A.java', 'content': 'import example.B;\nclass A {}'},
            {'file_path': 'src/B.java', 'content': 'class B {}'},
            {'file_path': 'tests/ATest.java', 'content': 'class ATest {}'},
        ])
        self.assertEqual({item[0] for item in preprocess.extract_structure(structure)[0]},
                         {'src/A.java', 'src/B.java', 'tests/ATest.java'})
        calls = []

        class FakeModel:
            def codegen(self, messages, num_samples=1):
                calls.append(messages)
                response = '```\nsrc/A.java\nsrc/B.java\n```' if len(calls) == 1 else '```\nsrc/B.java\nsrc/A.java\n```'
                return [{'response': response, 'usage': {}}]

        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                Path('repo_structures').mkdir()
                Path('repo_structures/case_1.json').write_text(json.dumps({'structure': structure}))
                with model_factory(lambda **kwargs: FakeModel()):
                    result, _, _ = java_localizer(author, imports)('case_1', structure, 'Original bug report',
                                                                 'fake-local', logging.getLogger('test')).file_localize_with_g()
            finally:
                os.chdir(previous)
        self.assertEqual(result, ['src/B.java', 'src/A.java'])
        self.assertEqual(len(calls), 2)
        first = '\n'.join(item['content'] for item in calls[0])
        reflection = calls[1][0]['content']
        self.assertIn('ATest.java', first)
        self.assertIn('file1.java', first)
        self.assertNotIn('file1.py', first)
        self.assertIn('import example.B;', reflection)
        self.assertIn('Original bug report', reflection)
        self.assertIs(author.show_project_structure, original_show)
        self.assertEqual(author.file_summary, original_prompt)


if __name__ == '__main__':
    unittest.main()
