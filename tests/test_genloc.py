"""Behavioral checks for retrieval boundaries and real exploration orchestration."""
import json
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / p) for p in ('.runtime/genloc-deps', '.runtime/rrl-deps', '.runtime/igsil-deps', 'src')]
from bug_localization.genloc import explore, shortlist, run
from bug_localization.genloc_runtime import SampleFailure
from bug_localization.batch import aggregate_results
from bug_localization.bm25 import ranking_metrics


class GenLocFlowTests(unittest.TestCase):
    def test_top_chunk_cutoff_precedes_file_deduplication(self):
        chunks = [{'file_path': 'a.py', 'chunk_id': str(i)} for i in range(300)]
        chunks.append({'file_path': 'b.py', 'chunk_id': 'b'})
        files, ranked = shortlist(chunks, list(range(301, 0, -1)))
        self.assertEqual(files, ['a.py'])
        self.assertEqual(len(ranked), 300)

    def test_nonfinite_scores_cannot_silently_become_a_ranking(self):
        with self.assertRaises(ValueError):
            shortlist([{'file_path': 'a.py', 'chunk_id': 'a'}], [float('nan')])

    def test_exploration_can_find_and_read_a_file_outside_initial_retrieval(self):
        from bug_localization.genloc_tools import AuthorCode
        author = AuthorCode()
        files = [{'filepath': 'a.py', 'filename': 'a.py', 'methods': []},
                 {'filepath': 'pkg/target.py', 'filename': 'target.py',
                  'methods': [{'signature': 'fix(self)', 'body': 'def fix(self):\n    return 7'}]}]
        outputs = [
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'c1', 'type': 'function', 'function': {'name': 'search_file', 'arguments': '{"filename":"target.py"}'}}]},
            {'role': 'assistant', 'content': None, 'tool_calls': [
                {'id': 'c2', 'type': 'function', 'function': {'name': 'get_method_body',
                 'arguments': '{"filepath":"pkg/target.py","method_signature":"fix(self)"}'}}]},
            {'role': 'assistant', 'content': json.dumps({'analysis_of_the_bug_report': 'method evidence',
             'ranked_list': [{'file': 'pkg/target.py', 'justification': 'the inspected body returns seven'}]})}]
        seen = []
        def complete(messages, tools, **kwargs):
            seen.append(json.loads(json.dumps({'messages': messages, **kwargs})))
            return outputs.pop(0)
        generator = types.SimpleNamespace(complete=complete)
        with tempfile.TemporaryDirectory() as tmp:
            result = explore('The return value is wrong', files, ['a.py'], author,
                             generator, Path(tmp), {'max_iterations': 9})
            self.assertEqual(result['ranking'], ['pkg/target.py'])
            self.assertEqual(result['ranking_outside_initial_candidates'], ['pkg/target.py'])
            self.assertEqual(result['method_body_calls'], 1)
            self.assertEqual(seen[0]['tool_choice'], 'required')
            self.assertEqual(seen[1]['tool_choice'], 'auto')
            self.assertIn('return 7', seen[2]['messages'][-1]['content'])
            self.assertEqual(len(json.loads((Path(tmp) / 'tool_calls.json').read_text())), 2)

    def test_first_response_cannot_skip_required_tool_call(self):
        from bug_localization.genloc_tools import AuthorCode
        author = AuthorCode()
        generator = types.SimpleNamespace(complete=lambda *a, **k: {'role': 'assistant', 'content': '{}'})
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, 'actual tool call'):
                explore('report', [{'filepath': 'a.py', 'filename': 'a.py', 'methods': []}],
                        ['a.py'], author, generator, Path(tmp), {'max_iterations': 9})

    def test_failed_pilot_report_stays_in_full_denominator(self):
        ok = {'status': 'ok', 'metrics': ranking_metrics(['a.py'], ['a.py', 'b.py'], 10), 'missing_gold': []}
        failed = {'status': 'failed', 'repository': 'x/y', 'issue_id': 1, 'error_type': 'ValueError', 'error': 'bad JSON'}
        summary = aggregate_results([ok, failed], 10, 2)
        self.assertEqual(summary['metrics']['MAP@10'], .25)
        self.assertEqual(summary['metrics']['Top-1'], .5)


class GenLocFullRunTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name)
        self.config = json.loads((PROJECT / 'configs/experiments/genloc_pilot6_v3.json').read_text())
        self.config.update(base_config='base.json', selection_manifest='selection.json',
                           max_samples=2294, stop_after_failures=0, purpose='full frozen cohort')
        (self.project / 'base.json').write_text((PROJECT / 'configs/retrieval/bm25.json').read_text())
        (self.project / 'selection.json').write_text(json.dumps({'selection_rule': 'all rows'}))
        environment = self.project / '.runtime/genloc-deps'
        environment.mkdir(parents=True)
        (environment / 'environment.json').write_text('{}')
        self.selected = [{'dataset_row': i, 'report': {'repo_name': 'x/y', 'issue_id': i,
                         'before_fix_sha': 'a' * 40}} for i in range(3)]
        self.selection = {'selection_sha256': 'fixed', 'selection_rule': 'all rows'}
        self.stack = ExitStack()
        patches = {
            'bug_localization.genloc.select_reports': {'return_value': (self.selected, self.selection)},
            'bug_localization.genloc_tools.AuthorCode': {'return_value': types.SimpleNamespace(provenance={})},
            'bug_localization.genloc_runtime.LocalToolGenerator': {'return_value': types.SimpleNamespace(
                identity={}, calls=0, start_case=lambda case: None)},
            'bug_localization.genloc_embedding.CodeXEmbed': {'return_value': types.SimpleNamespace(
                identity={}, close=lambda: None)},
            'bug_localization.genloc.prepare_report': {'return_value': (None, ['a.py'], 'report')},
            'bug_localization.genloc.get_snapshot': {'return_value': (self.project, {})},
            'bug_localization.genloc.collect_files': {'return_value': ([{'file_path': 'a.py', 'sha256': 'frozen'}], [])},
        }
        self.mocks = {name: self.stack.enter_context(patch(name, **kwargs)) for name, kwargs in patches.items()}
        self.result = {'ranking': ['a.py'], 'initial_ranking': ['a.py'], 'query_truncated': False}

    def tearDown(self):
        self.stack.close()
        self.tmp.cleanup()

    def test_explicit_full_selection_limit_and_failure_policy(self):
        checked = run(self.project, self.config, Path('full'), check_only=True)
        self.assertEqual(checked['selected_samples'], 3)
        self.assertEqual(self.mocks['bug_localization.genloc.select_reports'].call_args.kwargs['max_samples'], 2294)
        with patch('bug_localization.genloc.localize', side_effect=[SampleFailure('budget'), SampleFailure('JSON'), dict(self.result)]):
            folder, summary = run(self.project, self.config, Path('full'))
        self.assertEqual(summary['status'], 'completed_with_failures')
        self.assertEqual(summary['pending_samples'], 0)
        self.assertEqual(summary['failed_samples'], 2)
        self.assertEqual(summary['metrics']['MAP@10'], 1 / 3)
        old_failed = (folder / 'cases/0001/record.json').read_bytes()
        with patch('bug_localization.genloc.localize') as localize:
            _, resumed = run(self.project, self.config, Path('full'))
            localize.assert_not_called()
        self.assertEqual(resumed, summary)
        self.assertEqual((folder / 'cases/0001/record.json').read_bytes(), old_failed)

    def test_infrastructure_failure_preserves_pending_and_resume_checksums(self):
        with patch('bug_localization.genloc.localize', side_effect=[dict(self.result), OSError('service unavailable')]):
            with self.assertRaises(OSError):
                run(self.project, self.config, Path('full'))
        folder = self.project / 'full'
        summary = json.loads((folder / 'summary.json').read_text())
        self.assertEqual((summary['status'], summary['successful_samples'], summary['failed_samples'], summary['pending_samples']),
                         ('blocked_infrastructure', 1, 0, 2))
        self.assertFalse((folder / 'cases/0002/record.json').exists())
        with patch('bug_localization.genloc.localize', side_effect=lambda *a: dict(self.result)) as localize:
            _, summary = run(self.project, self.config, Path('full'))
            self.assertEqual(localize.call_count, 2)
        self.assertEqual(summary['successful_samples'], 3)
        original_summary = (folder / 'summary.json').read_bytes()
        (folder / 'cases/0001/result.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            run(self.project, self.config, Path('full'))
        self.assertEqual((folder / 'summary.json').read_bytes(), original_summary)


if __name__ == '__main__':
    unittest.main()
