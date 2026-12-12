"""GHRB source/query boundary and inherited BLAgent execution guarantees."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import test_blagent_bench4bl as java_tests

PROJECT = Path(__file__).resolve().parents[1]


class GHRBRunnerTests(java_tests.JavaRunnerTests):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('ghrb_blagent_runner_test',
            PROJECT / 'scripts/experiments/run_blagent_ghrb.py')
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)


class GHRBInputsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bug_localization import blagent_ghrb
        cls.inputs = blagent_ghrb

    def test_body_contains_title_once_and_all_labels_survive(self):
        row = {'repo_name': 'example/project', 'issue_id': 'example_project-1',
               'before_fix_sha': 'a' * 40, 'title': 'Do not concatenate this title again',
               'body': 'Original title\n\nOriginal issue body',
               'updated_files': "['A.java', 'missing-added.java', 'config.xml']"}
        base = json.loads((PROJECT / 'configs/retrieval/ghrb/bm25.json').read_text())
        documents = [{'file_path': 'A.java', 'sha256': 'source', 'content': 'class A {}'}]
        with patch.object(self.inputs, 'source_documents', return_value=(documents, [], 'inventory')):
            gold, query, docs, _, inputs = self.inputs.case_inputs(PROJECT, row, base)
        self.assertEqual(query, row['body'])
        self.assertEqual(gold, ['A.java', 'missing-added.java', 'config.xml'])
        self.assertEqual(inputs['gold_files'], gold)
        self.assertEqual(docs, documents)
        self.assertEqual(inputs['source_commit'], row['before_fix_sha'])
        self.assertIn('unpatched buggy_commit', inputs['source_semantics'])
        self.assertNotIn('release', inputs['source_semantics'])

    def test_selection_rejects_changed_query_or_incomplete_full_dataset(self):
        row = {'repo_name': 'example/project', 'issue_id': 'example_project-1',
               'before_fix_sha': 'a' * 40, 'body': 'Title\nBody', 'updated_files': "['A.java']"}
        entry = {'position': 1, 'dataset_row': 0, 'repository': row['repo_name'],
                 'issue_id': row['issue_id'], 'before_fix_sha': row['before_fix_sha'],
                 'query_sha256': hashlib.sha256(json.dumps({'body': row['body']}, sort_keys=True).encode()).hexdigest(),
                 'labels_sha256': hashlib.sha256(row['updated_files'].encode()).hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'base.json').write_text((PROJECT / 'configs/retrieval/ghrb/bm25.json').read_text())
            selection = {'samples': [entry], 'selection_sha256': self.inputs.digest([entry]),
                         'dataset_metadata_sha256': 'metadata'}
            (root / 'selection.json').write_text(json.dumps(selection))
            config = {'base_config': 'base.json', 'selection_manifest': 'selection.json',
                      'java_protocol': self.inputs.JAVA_PROTOCOL,
                      'dataset_protocol': self.inputs.GHRB_PROTOCOL, 'require_full_dataset': False}
            with patch('datasets.load_from_disk', return_value={'test': [row]}), \
                 patch.object(self.inputs, 'sha256_file', return_value='metadata'):
                _, selected, frozen = self.inputs.load_selection(root, config)
                self.assertEqual(len(selected), 1)
                self.assertEqual(frozen, selection)
                with self.assertRaisesRegex(ValueError, 'every one of the 134'):
                    self.inputs.load_selection(root, {**config, 'require_full_dataset': True})
                row['body'] = 'Changed report'
                with self.assertRaisesRegex(ValueError, 'report/query/label identity'):
                    self.inputs.load_selection(root, config)

    def test_normal_java_matches_frozen_tools_exactly(self):
        source = java_tests.JavaToolsTests.SOURCE
        self.assertEqual(self.inputs.extract_java_signature_tree(source),
                         self.inputs.java_tools.extract_java_signature_tree(source))
        anchors = ['return x + 123;']
        self.assertEqual(self.inputs.GHRBJavaCodePruner(source, anchors).prune(),
                         self.inputs.java_tools.JavaCodePruner(source, anchors).prune())

    def test_invalid_java_retains_source_and_audits_partial_declarations(self):
        source = 'class Fixture { void broken() { int x = ; } void valid() { return; } }'
        documents = [{'file_path': 'fixtures/Fixture.java', 'sha256': 'raw-file-sha', 'content': source}]
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            with self.inputs.source_context(documents, case):
                skeleton = self.inputs.extract_java_signature_tree(source)
                evidence = self.inputs.GHRBJavaCodePruner(source, ['int x = ;']).prune()
            self.assertIn('Java syntax errors in original source', skeleton)
            self.assertIn('ERROR: lines', skeleton)
            self.assertIn('void valid()', skeleton)
            self.assertNotIn('return;', skeleton)
            self.assertEqual(evidence, source)
            audit = self.inputs.audit_source_fallbacks(case, documents)
            self.assertEqual(audit['fallback_calls'], 2)
            self.assertEqual(audit['affected_file_count'], 1)
            self.assertEqual(audit['events'][0]['candidate_files'][0]['source_sha256'], 'raw-file-sha')
            audit['events'][0]['candidate_files'][0]['source_sha256'] = 'tampered'
            (case / 'java_source_fallbacks.json').write_text(json.dumps(audit))
            with self.assertRaisesRegex(self.inputs.JavaSourceIntegrityError, 'candidate identity'):
                self.inputs.audit_source_fallbacks(case, documents)

    def test_error_coordinates_survive_large_unicode_source(self):
        source = '// Unicode prefix π\n' * 300 + 'class Fixture { void broken() { int x = ; } }'
        for _ in range(5):
            _, root, errors = self.inputs.parse_with_diagnostics(source)
            self.assertTrue(root.has_error)
            self.assertEqual(errors[0]['start_line'], 301)
            self.assertEqual(json.loads(json.dumps(errors)), errors)
            self.assertIn('lines 301-301', self.inputs.extract_java_signature_tree(source))


if __name__ == '__main__':
    unittest.main()
