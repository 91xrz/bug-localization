"""LocAgent boundaries and original tool protocol, without model inference."""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT / '.runtime/locagent/upstream'
sys.path[:0] = [str(PROJECT / '.runtime/locagent/deps'),
               str(PROJECT / '.runtime/agentless-deps'), str(PROJECT / 'src')]
os.environ.setdefault('LITELLM_LOCAL_MODEL_COST_MAP', 'True')
from bug_localization import locagent


def record():
    return {'instance_id': 'example__repo-1', 'repo': 'example/repo',
            'base_commit': 'a' * 40, 'problem_statement': 'A lookup returns the wrong value.',
            'source_path': '/unused/source', 'dataset_row_index': 0}


def reply(content):
    return {'id': 'test', 'object': 'chat.completion', 'created': 0, 'model': 'local-test',
            'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': content},
                         'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 10, 'total_tokens': 20}}


class ScriptedModel:
    def __init__(self, outputs):
        self.outputs = outputs
        self.history = []

    def complete(self, messages, tools, path, seed):
        self.history.append(deepcopy(messages))
        return reply(self.outputs[min(len(self.history) - 1, len(self.outputs) - 1)])


class LocAgentBoundaryTests(unittest.TestCase):
    def test_input_allowlist_rejects_gold_and_duplicate_ids(self):
        locagent.validate_inputs([record()])
        for rows in ([], [record(), record()], [dict(record(), gold_files=['secret.py'])],
                     [dict(record(), instance_id='../escape')],
                     [dict(record(), base_commit='main')]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                locagent.validate_inputs(rows)

    def test_failures_stay_in_denominator_and_all_gold_is_strict(self):
        predictions = [
            {'instance_id': 'a', 'status': 'ok', 'ranked_files': ['one.py', 'other.py', 'two.py']},
            {'instance_id': 'b', 'status': 'failed', 'ranked_files': ['gold.py']},
        ]
        gold = [{'instance_id': 'a', 'gold_files': ['one.py', 'two.py', 'missing.py']},
                {'instance_id': 'b', 'gold_files': ['gold.py']}]
        result = locagent.evaluate(predictions, gold)
        self.assertEqual(result['denominator'], 2)
        self.assertEqual(result['metrics']['reciprocal_rank'], 0.5)
        self.assertAlmostEqual(result['metrics']['average_precision'], (1 + 2 / 3) / 6)
        self.assertEqual(result['metrics']['hit_at_1'], 0.5)
        self.assertEqual(result['metrics']['all_gold_at_5'], 0)
        self.assertEqual(result['per_instance'][1]['ranked_files'], [])

    def test_metrics_reject_empty_duplicate_or_mismatched_cases(self):
        prediction = {'instance_id': 'a', 'status': 'ok', 'ranked_files': ['one.py']}
        gold = [{'instance_id': 'a', 'gold_files': ['one.py']}]
        for predictions, labels in (([], []), ([prediction, prediction], gold),
                                    ([prediction], gold + gold),
                                    ([dict(prediction, ranked_files=['one.py', 'one.py'])], gold),
                                    ([prediction], [{'instance_id': 'other', 'gold_files': ['x.py']}])):
            with self.subTest(predictions=predictions), self.assertRaises(ValueError):
                locagent.evaluate(predictions, labels)

    def test_remote_endpoint_is_rejected_before_opening_manifest(self):
        for endpoint in ('https://example.com', 'http://127.0.0.1/v1',
                         'http://user:pass@localhost:9000', 'http://127.0.0.1/?x=1'):
            with self.subTest(endpoint=endpoint), self.assertRaises(ValueError):
                locagent.LocalModel(PROJECT, {'inference_endpoint': endpoint})


@unittest.skipUnless(UPSTREAM.exists() and (PROJECT / '.runtime/locagent/deps/litellm').exists(),
                     'Prepare pinned LocAgent checkout and isolated dependencies first')
class OriginalProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(UPSTREAM))
        from util.runtime import function_calling
        from util.runtime.fn_call_converter import convert_fncall_messages_to_non_fncall_messages
        cls.tools = function_calling.get_tools(True, True, True)
        cls.to_wire = staticmethod(convert_fncall_messages_to_non_fncall_messages)

    def run_trajectory(self, outputs, operations=None, max_steps=5):
        model = ScriptedModel(outputs)
        operations = operations or Mock()
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / 'sample'
            result = locagent.trajectory(record(), operations, model,
                                         {'max_steps': max_steps, 'seed': 42}, folder, 0)
            saved = json.loads((folder / 'trajectory.json').read_text())
        return result, saved, model

    def test_original_converter_parser_and_three_named_tools(self):
        operations = Mock()
        operations.search_code_snippets.return_value = 'Search result for lookup'
        operations.get_entity_contents.return_value = 'def lookup(): return 1'
        operations.explore_tree_structure.return_value = 'pkg/module.py'
        outputs = [
            '<function=search_code_snippets>\n<parameter=search_terms>["lookup"]</parameter>',
            '<function=get_entity_contents>\n<parameter=entity_names>["pkg/module.py:lookup"]</parameter>\n</function>',
            '<function=explore_tree_structure>\n<parameter=start_entities>["pkg"]</parameter>\n<parameter=traversal_depth>1</parameter>\n</function>',
            '```\npkg/module.py\nfunction: lookup\n```\n<function=finish>\n</function>',
        ]
        result, saved, model = self.run_trajectory(outputs, operations)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(len(result['tool_calls']), 3)
        self.assertIn('pkg/module.py', result['final_output'])
        operations.search_code_snippets.assert_called_once_with(search_terms=['lookup'])
        operations.get_entity_contents.assert_called_once_with(entity_names=['pkg/module.py:lookup'])
        operations.explore_tree_structure.assert_called_once_with(start_entities=['pkg'], traversal_depth=1)
        wire = self.to_wire(model.history[-1], self.tools, add_in_context_learning_example=False)
        self.assertEqual(wire[0]['content'].count('---- BEGIN FUNCTION #1:'), 1)
        self.assertTrue(any('EXECUTION RESULT of [search_code_snippets]' in x['content'] for x in wire))
        self.assertEqual(saved['status'], 'ok')

    def test_unknown_tool_retries_stop_at_hard_limit(self):
        operations = Mock()
        result, saved, model = self.run_trajectory(
            ['<function=execute_bash>\n<parameter=command>touch unwanted</parameter>\n</function>'],
            operations, max_steps=3)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(model.history), 3)
        self.assertEqual(len(result['parse_errors']), 3)
        self.assertEqual(operations.mock_calls, [])
        self.assertEqual(saved['tool_calls'], [])
        self.assertIn('Maximum', model.history[-1][-1]['content'])

    def test_generated_python_is_never_executed(self):
        operations = Mock()
        result, _, model = self.run_trajectory(
            ['<execute_ipython>raise RuntimeError("must not execute")</execute_ipython>'],
            operations, max_steps=2)
        self.assertEqual(result['status'], 'failed')
        self.assertEqual(len(model.history), 2)
        self.assertEqual(operations.mock_calls, [])

    def test_original_plain_finish_and_tool_failure_are_recorded(self):
        operations = Mock()
        operations.get_entity_contents.side_effect = ValueError('entity is missing')
        result, saved, _ = self.run_trajectory([
            '<function=get_entity_contents>\n<parameter=entity_names>["pkg/no.py"]</parameter>\n</function>',
            '```\npkg/module.py\n```\n<finish></finish>',
        ], operations)
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(result['tool_calls'][0]['status'], 'error')
        self.assertIn('ValueError', result['tool_calls'][0]['observation'])
        self.assertIn('pkg/module.py', saved['final_output'])

    def test_context_overflow_and_truncated_generation_are_explicit_failures(self):
        model = locagent.LocalModel.__new__(locagent.LocalModel)
        model.endpoint, model.alias = 'http://127.0.0.1:1', 'fixture'
        model.config = {'temperature': 1.0, 'max_new_tokens': 5,
                        'max_context_tokens': 20, 'request_timeout': 7}
        messages = [{'role': 'system', 'content': 'Test'}, {'role': 'user', 'content': 'Locate'}]
        truncated = reply('unfinished')
        truncated['choices'][0]['finish_reason'] = 'length'
        for responses, expected_calls in (([{'prompt': 'x'}, {'tokens': list(range(16))}], 2),
                                          ([{'prompt': 'x'}, {'tokens': [1]}, truncated], 3)):
            with self.subTest(expected_calls=expected_calls), tempfile.TemporaryDirectory() as temporary:
                path = Path(temporary) / 'call.json'
                with patch.object(locagent, 'request_json', side_effect=responses) as request:
                    with self.assertRaises(ValueError):
                        model.complete(messages, self.tools, path, seed=42)
                self.assertEqual(request.call_count, expected_calls)
                self.assertEqual(json.loads(path.read_text())['status'], 'failed')
                self.assertEqual(messages[0]['content'], 'Test')


if __name__ == '__main__':
    unittest.main()
