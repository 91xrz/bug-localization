import importlib.util
import json
from contextlib import contextmanager, ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'src'))
from bug_localization.blagent_bench4bl import (
    JavaCodePruner, JavaSourceIntegrityError, extract_java_signature_tree, java_author_modules, load_selection)
from bug_localization.embeddings import digest


class JavaToolsTests(unittest.TestCase):
    SOURCE = '''package demo;
import java.util.List;
public class Outer<T> {
    String label = "中文";
    public Outer() { this.label = "constructor-body"; }
    @Deprecated public int kept(int x) { return x + 123; }
    public int removed() { return 999; }
    public static class Nested {
        public void work() { System.out.println("nested-body"); }
    }
}
'''

    def test_signatures_retain_nested_types_overloads_and_unicode_without_bodies(self):
        skeleton = extract_java_signature_tree(self.SOURCE)
        self.assertIn('class Outer<T>', skeleton)
        self.assertIn('public Outer()', skeleton)
        self.assertIn('@Deprecated public int kept(int x)', skeleton)
        self.assertIn('class Nested', skeleton)
        self.assertIn('public void work()', skeleton)
        for body in ('return x + 123', 'return 999', 'constructor-body', 'nested-body'):
            self.assertNotIn(body, skeleton)

    def test_pruner_keeps_full_anchored_method_and_imports_collapses_others(self):
        pruned = JavaCodePruner(self.SOURCE, ['return x + 123;']).prune()
        self.assertIn('@Deprecated public int kept(int x) { return x + 123; }', pruned)
        self.assertIn('import java.util.List;', pruned)
        self.assertIn('String label = "中文";', pruned)
        for body in ('return 999', 'constructor-body', 'nested-body'):
            self.assertNotIn(body, pruned)
        self.assertIn('public int removed() { /* ... */ }', pruned)

    def test_anchor_across_two_methods_preserves_both_verbatim(self):
        anchor = 'return x + 123; }\n    public int removed() { return 999;'
        self.assertIn(anchor, JavaCodePruner(self.SOURCE, [anchor]).prune())

    def test_anchor_inside_nested_type_is_not_lost(self):
        pruned = JavaCodePruner(self.SOURCE, ['System.out.println("nested-body");']).prune()
        self.assertIn('public void work() { System.out.println("nested-body"); }', pruned)
        self.assertNotIn('return x + 123', pruned)

    def test_invalid_source_and_missing_anchor_fail_explicitly(self):
        with self.assertRaisesRegex(JavaSourceIntegrityError, 'parse error'):
            extract_java_signature_tree('class Broken { void f( }')
        with self.assertRaisesRegex(JavaSourceIntegrityError, 'does not occur'):
            JavaCodePruner(self.SOURCE, ['inventedEvidence();'])

    def test_package_info_is_valid_without_type_declarations(self):
        self.assertEqual(extract_java_signature_tree('package demo;'), 'package demo;\n')

    def test_anonymous_field_class_methods_are_not_members_of_enclosing_type(self):
        source = 'class Outer { Runnable worker=new Runnable(){public void run(){task();}}; void outer(){} }'
        skeleton = extract_java_signature_tree(source)
        self.assertIn('class Outer', skeleton)
        self.assertIn('void outer()', skeleton)
        self.assertNotIn('void run()', skeleton)

    def test_enum_constant_anonymous_methods_do_not_hide_regular_enum_methods(self):
        source = 'enum Mode { ONE { public void inner(){} }; public void regular(){} }'
        skeleton = extract_java_signature_tree(source)
        self.assertIn('enum Mode', skeleton)
        self.assertIn('void regular()', skeleton)
        self.assertNotIn('void inner()', skeleton)

    def test_original_author_binding_is_restored_even_on_error(self):
        from types import SimpleNamespace
        original = lambda _: 'python'
        agent = SimpleNamespace(extract_signature_tree=original)
        query = ('You rewrite Python bug reports.\nExample:\nBug: Python example\n'
                 'Output only the rewritten query text.')
        queries = SimpleNamespace(STRUCTURAL_SYSTEM_PROMPT=query, BEHAVIORAL_SYSTEM_PROMPT=query,
                                  SYSTEM_PROMPT='unused Python prompt')
        prompts = SimpleNamespace(RANKER_AGENT_PROMPT='Inspect fileA.py',
                                  EVIDENCE_ANCHORED_RERANKER_PROMPT='Rank fileB.py',
                                  FUNCTION_LEVEL_LOCALIZATION_PROMPT='unused Python prompt')
        author = {'agent': agent, 'queries': queries, 'prompts': prompts}
        with patch('bug_localization.blagent.author_modules', return_value=(author, {})):
            with self.assertRaises(RuntimeError):
                with java_author_modules(PROJECT, {}) as (modules, _):
                    self.assertIs(modules['agent'].extract_signature_tree, extract_java_signature_tree)
                    self.assertIn('Java bug reports', queries.STRUCTURAL_SYSTEM_PROMPT)
                    self.assertIn('NullPointerException', queries.STRUCTURAL_SYSTEM_PROMPT)
                    self.assertIn('ExecutorService', queries.BEHAVIORAL_SYSTEM_PROMPT)
                    self.assertEqual(prompts.RANKER_AGENT_PROMPT, 'Inspect fileA.java')
                    self.assertEqual(prompts.EVIDENCE_ANCHORED_RERANKER_PROMPT, 'Rank fileB.java')
                    self.assertEqual(queries.SYSTEM_PROMPT, 'unused Python prompt')
                    self.assertEqual(prompts.FUNCTION_LEVEL_LOCALIZATION_PROMPT, 'unused Python prompt')
                    identity = modules['java_prompt_identity']
                    self.assertEqual(len(identity['prompts']), 4)
                    self.assertTrue(all(p['author_sha256'] != p['effective_sha256']
                                        for p in identity['prompts'].values()))
                    raise RuntimeError('interrupted')
        self.assertIs(agent.extract_signature_tree, original)
        self.assertEqual(queries.STRUCTURAL_SYSTEM_PROMPT, query)
        self.assertEqual(queries.BEHAVIORAL_SYSTEM_PROMPT, query)
        self.assertEqual(prompts.RANKER_AGENT_PROMPT, 'Inspect fileA.py')
        self.assertEqual(prompts.EVIDENCE_ANCHORED_RERANKER_PROMPT, 'Rank fileB.py')


class JavaRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = PROJECT / 'scripts/experiments/run_blagent_bench4bl.py'
        spec = importlib.util.spec_from_file_location('java_blagent_runner_test', path)
        cls.runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.runner)

    @contextmanager
    def fake_runtime(self, root, reports=1):
        semantic = root / 'semantic.json'
        semantic.write_text('{}')
        config = {'semantic_config': str(semantic), 'retrieval_lock': str(root / 'retrieval.lock')}
        samples = []
        for i in range(reports):
            row = {'repo_name': 'Bench4BL/Commons_CSV', 'issue_id': i + 1, 'before_fix_sha': 'a' * 40}
            samples.append({'dataset_row': i, 'report': row})
        entries = [{'position': i + 1, 'dataset_row': s['dataset_row'], 'repository': s['report']['repo_name'],
                    'issue_id': s['report']['issue_id'], 'before_fix_sha': s['report']['before_fix_sha']}
                   for i, s in enumerate(samples)]
        selection = {'samples': entries, 'selection_sha256': digest(entries)}
        documents = [{'file_path': 'A.java', 'content': 'class A {}', 'sha256': 'source'}]
        inputs = {'query': 'report', 'candidate_files': [{'file_path': 'A.java', 'sha256': 'source'}]}
        generator = SimpleNamespace(identity={}, server_properties={}, calls=0, start_case=lambda _: None)
        embedder = SimpleNamespace(identity={}, tokenizer=None, fingerprint='test', close=lambda: None)

        @contextmanager
        def modules(*args):
            yield {'java_prompt_identity': {}}, {}

        with ExitStack() as stack:
            for name, value in {'load_selection': ({}, samples, selection),
                                'ServerGenerator': generator, 'LocalEmbedder': embedder,
                                'RoutingChunkCache': None, 'version': 'test',
                                'case_inputs': (['A.java', 'missing.java'], 'report', documents, [], inputs)}.items():
                stack.enter_context(patch.object(self.runner, name, return_value=value))
            stack.enter_context(patch.object(self.runner, 'java_author_modules', modules))
            infer = stack.enter_context(patch.object(self.runner.blagent, 'localize',
                return_value={'ranking': ['A.java'], 'phase1_ranking': ['A.java']}))
            yield config, infer

    def test_completed_worker_resumes_and_rejects_result_tampering(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.fake_runtime(root) as (config, infer):
                first = self.runner.worker(config, root / 'run')
                resumed = self.runner.worker(config, root / 'run')
                self.assertEqual(first, resumed)
                self.assertEqual(infer.call_count, 1)
                self.assertEqual(first['metrics']['MAP@10'], .5)
                (root / 'run/cases/0001/result.json').write_text('{}')
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    self.runner.worker(config, root / 'run')

    def test_model_failure_preserves_denominator_and_continues(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.fake_runtime(root, 2) as (config, infer):
                infer.side_effect = [ValueError('Inference truncated or exhausted the output budget'),
                                     {'ranking': ['A.java'], 'phase1_ranking': ['A.java']}]
                result = self.runner.worker(config, root / 'run')
                self.assertEqual(result['status'], 'completed_with_failures')
                self.assertEqual(result['failed_samples'], 1)
                self.assertEqual(result['metrics']['MAP@10'], .25)

    def test_infrastructure_outage_stops_without_finalizing_report_as_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.fake_runtime(root, 2) as (config, infer):
                infer.side_effect = ConnectionError('server disconnected')
                with self.assertRaises(ConnectionError):
                    self.runner.worker(config, root / 'run')
                result = json.loads((root / 'run/summary.json').read_text())
                self.assertEqual(result['status'], 'stopped_infrastructure_failure')
                self.assertEqual(result['pending_samples'], 2)
                self.assertFalse((root / 'run/cases/0001/record.json').exists())

    def test_input_validation_failure_stays_pending(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.fake_runtime(root) as (config, infer):
                with patch.object(self.runner, 'case_inputs', side_effect=ValueError('source checksum mismatch')):
                    with self.assertRaisesRegex(ValueError, 'source checksum'):
                        self.runner.worker(config, root / 'run')
                self.assertEqual(infer.call_count, 0)
                summary = json.loads((root / 'run/summary.json').read_text())
                self.assertEqual(summary['pending_samples'], 1)
                self.assertEqual(summary['failed_samples'], 0)
                self.assertFalse((root / 'run/cases/0001/record.json').exists())

    def test_interrupted_attempt_is_preserved_and_can_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            case = root / 'run/cases/0001'
            case.mkdir(parents=True)
            previous = '{"status":"running","request":"old"}'
            (case / 'call_001.json').write_text(previous)
            with self.fake_runtime(root) as (config, infer):
                result = self.runner.worker(config, root / 'run')
                self.assertEqual(result['status'], 'completed')
                self.assertEqual(infer.call_count, 1)
                self.assertEqual((root / 'run/incomplete_attempts/0001/0001/call_001.json').read_text(), previous)
                self.assertFalse((case / 'call_001.json').exists())

    def test_java_parser_failure_stops_pending_during_agent_execution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.fake_runtime(root) as (config, infer):
                infer.side_effect = JavaSourceIntegrityError('Java Tree-sitter parse error')
                with self.assertRaises(JavaSourceIntegrityError):
                    self.runner.worker(config, root / 'run')
                self.assertFalse((root / 'run/cases/0001/record.json').exists())
                summary = json.loads((root / 'run/summary.json').read_text())
                self.assertEqual(summary['failed_samples'], 0)
                self.assertEqual(summary['pending_samples'], 1)

    def test_cache_and_unknown_errors_stop_pending_inside_localize(self):
        errors = [ValueError('Embedding cache identity mismatch'),
                  ValueError('Chunk cache checksum mismatch'),
                  ValueError('Invalid retrieval scores'),
                  json.JSONDecodeError('invalid cache JSON', '{', 1),
                  KeyError('cache_key'), TypeError('unexpected cache value')]
        for error in errors:
            with self.subTest(error=repr(error)), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                with self.fake_runtime(root) as (config, infer):
                    infer.side_effect = error
                    with self.assertRaises(type(error)):
                        self.runner.worker(config, root / 'run')
                    summary = json.loads((root / 'run/summary.json').read_text())
                    self.assertEqual(summary['failed_samples'], 0)
                    self.assertEqual(summary['pending_samples'], 1)
                    self.assertFalse((root / 'run/cases/0001/record.json').exists())

    def test_only_ear_response_parser_json_schema_errors_are_model_outcomes(self):
        for response in ('not json', '{}', '{"ranked_files":["invented.java"]}', '[]'):
            with self.subTest(response=response):
                try:
                    self.runner.blagent.parse_ranking(response, ['A.java'])
                except (ValueError, KeyError, TypeError) as error:
                    self.assertTrue(self.runner.is_model_outcome_error(error))
                else:
                    self.fail('Expected an invalid model response')

    def test_reviewed_budget_exception_never_accepts_source_parsing_error(self):
        okay = {'status': 'ok'}
        budget = {'status': 'failed', 'error_type': 'ValueError',
                  'error': 'Inference truncated or exhausted the output budget'}
        with self.assertRaises(ValueError):
            self.runner.validate_gate_failures([okay, budget])
        self.runner.validate_gate_failures([okay, budget], True)
        parsing = {**budget, 'error': 'Java Tree-sitter parse error'}
        with self.assertRaises(ValueError):
            self.runner.validate_gate_failures([okay, parsing], True)


if __name__ == '__main__':
    unittest.main()
