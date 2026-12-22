from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / path) for path in ('src', 'scripts/experiments', 'scripts/analysis',
                                              '.runtime/locagent/java-deps')]
sys.path.append(str(ROOT / '.runtime/genloc-deps'))

import audit_locagent as audit
from bug_localization.locagent_ghrb import files_in_observation, fit, localize, trajectory
from bug_localization.locagent_java_index import parse_java
from bug_localization.locagent_java_graph import build_graph, graph_receipt
from bug_localization.locagent_java_tools import CFG, JavaTools, UPSTREAM, java_chunks, java_protocol
from bug_localization.recovery.inference import CONTEXT, ModelFailure
from run_locagent_ghrb import Ledger


def example():
    return {
        'src/p/Client.java': parse_java('''package p;
import api.Base;
import api.Helper;
class Client extends Base {
    private Helper worker;
    public int resolve(){
        return worker.parse("code");
    }
    public int resolve(int x){return x;}
    interface Nested extends Base {int another();}
}'''),
        'src/api/Base.java': parse_java('package api;\npublic interface Base {}'),
        'src/api/Helper.java': parse_java('''package api;
public class Helper {
    int parse(String raw) {return raw.length();}
}''')
    }


class GraphTest(unittest.TestCase):
    def test_java_spans_imports_invocations_and_overloads(self):
        docs = example()
        g, by_name = build_graph(docs)
        base = 'src/api/Base.java:Base'
        client = 'src/p/Client.java:Client'
        self.assertTrue(g.has_edge('src/p/Client.java', base, key='imports'))
        self.assertTrue(g.has_edge(client, base, key='inherits'))
        self.assertTrue(g.has_edge(client, client + '.Nested', key='contains'))
        self.assertTrue(g.has_edge(client + '.Nested', base, key='inherits'))
        self.assertTrue(g.has_edge(client + '.resolve', 'src/api/Helper.java:Helper.parse', key='invokes'))
        self.assertEqual(by_name['resolve'], [client + '.resolve', client + '.resolve#2'])
        self.assertEqual(g.nodes[client + '.resolve']['start_line'], 6)
        self.assertEqual(g.nodes[client + '.resolve']['end_line'], 8)
        self.assertEqual(graph_receipt(g, docs)['edges']['contains'], len(g)-1)

    def test_multibyte_and_malformed_source_keep_original_file(self):
        doc = parse_java('// 中文\nclass C {\n String echo() { return "你好"; }\n}')
        self.assertEqual(doc['items'][1]['start'], 3)
        doc = parse_java('class Oops { public void run( {')
        self.assertTrue(doc['syntax_error'])
        self.assertIn('x.java', build_graph({'x.java': doc})[0])

    def test_chunking_preserves_line_numbers(self):
        doc = parse_java('class T {\n' + ''.join(' int foo%d(){return %d;}\n' % (i, i) for i in range(90)) + '}')
        parts = list(java_chunks(doc))
        self.assertGreater(len(parts), 1)
        self.assertEqual('\n'.join(text for _, _, text in parts), doc['code'])
        for a, b, text in parts:
            self.assertEqual(text, '\n'.join(doc['code'].split('\n')[a-1:b]))

    def test_files_come_from_real_observations(self):
        paths = list(example())
        self.assertEqual(files_in_observation(' '.join([paths[1], paths[1], 'fake/F.java', paths[2]]), paths),
                         paths[1:])

    def test_context_never_truncates_the_issue(self):
        messages = [dict(role='system', content='instruction'), dict(role='user', content='report'),
                    dict(role='user', content='file\n' * 20000)]
        compact = fit(messages, lambda x: sum(len(m['content']) for m in x), 2048)
        self.assertEqual(compact[:2], messages[:2])
        self.assertLess(len(compact[-1]['content']), CONTEXT)
        with self.assertRaises(ModelFailure):
            fit(messages, lambda x: CONTEXT, 2048)

    def test_ledger_rejects_reordered_inputs_and_missing_calls(self):
        with TemporaryDirectory() as tmp:
            ledger = Ledger(Path(tmp), 0, None, {'counts': {}})
            with self.assertRaises(ValueError):
                ledger.count([dict(role='user', content='changed')])
            with self.assertRaises(ValueError):
                ledger.ask('unknown', [], 1024)


@unittest.skipUnless((UPSTREAM / 'util/process_output.py').exists(), 'LocAgent author files required')
class ToolsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        docs = example()
        docs.update({f'src/additional/F{i}.java': parse_java(f'class F{i} {{}}') for i in range(12)})
        cls.tools = JavaTools(docs)
        cls.paths = list(docs)
        cls.row = dict(repository='org/repo')

    def test_author_protocol_bound_to_java(self):
        prompt = java_protocol(audit)
        self.assertIn('10 distinct', prompt['task'])
        self.assertNotIn('.py', audit.tool_description(prompt['tools']))
        self.assertIn('*.java', audit.tool_description(prompt['tools']))
        self.assertEqual(self.tools.files('1. src/api/Base.java\nsrc/api/Base.java\ninvalid.java\nfile.py'),
                         [self.paths[1]])

    def test_three_author_operations_on_java(self):
        graph = self.tools
        text = graph.run('search_code_snippets', dict(search_terms=['Client.resolve']))
        self.assertIn('worker.parse', text)
        self.assertIn('src/p/Client.java', graph.run('search_code_snippets', dict(search_terms=['worker'])))
        text = graph.run('get_entity_contents', dict(entity_names=['src/api/Helper.java:Helper.parse']))
        self.assertIn('raw.length()', text)
        text = graph.run('explore_tree_structure', dict(start_entities=['src/api/Base.java:Base'],
                         direction='upstream', traversal_depth=1, dependency_type_filter="['inherits']"))
        self.assertIn('inherits-by', text)
        self.assertIn('src/p/Client.java:Client', text)
        with self.assertRaises(ValueError):
            graph.run('__getattribute__', {})

    def test_independent_histories_reciprocal_fusion_and_ten_unique(self):
        calls = []

        def ask(name, messages, budget, **params):
            calls.append(name)
            if name.endswith('step_01'):
                self.assertEqual(len(messages), 2)
                self.assertIn('Original issue text', messages[1]['content'])
                return '<function=search_code_snippets>\n<parameter=search_terms>["Client.resolve"]</parameter>\n'
            if name.endswith('step_02'):
                self.assertIn('worker.parse', messages[-1]['content'])
                chosen = self.paths[:2] if name.startswith('s0') else self.paths[1:3]
                return '\n'.join(chosen) + '\n<function=finish>\n'
            self.assertIn('extend_', name)
            self.assertIn('grammar', params)
            return '\n'.join([chr(96)*3, *self.paths[3:10], chr(96)*3])

        actual = localize(self.row, 'Original issue text', self.tools, audit, ask, lambda _: 200)
        self.assertEqual(len(calls), 5)
        self.assertEqual(actual['original'], [self.paths[1], self.paths[0], self.paths[2]])
        self.assertEqual(actual['original'], actual['recovered'])
        self.assertEqual(actual['continued'][:3], actual['original'])
        self.assertEqual(len(set(actual['ranking'])), CFG['files'])

    def test_failed_trajectory_gets_its_own_closure(self):
        def ask(name, messages, budget, **params):
            if '_step_' in name:
                raise ModelFailure('truncated')
            self.assertIn('grammar', params)
            return '\n'.join([chr(96)*3, *self.paths[:10], chr(96)*3, '<function=finish>', '</function>'])

        actual = trajectory(self.row, 'q', 1, self.tools, audit, ask, lambda _: 200)
        self.assertEqual(actual['first'], [])
        self.assertEqual(actual['files'], self.paths[:10])

    def test_partial_trajectory_never_becomes_a_prediction(self):
        def ask(name, *args, **kwargs):
            if name.startswith('s0'):
                return self.paths[0] + '\n<function=finish>\n'
            raise ModelFailure('unavailable output')
        actual = localize(self.row, 'q', self.tools, audit, ask, lambda _: 200)
        self.assertEqual(actual['status'], 'failed')
        self.assertIsNone(actual['ranking'])
        self.assertIsNone(actual['recovered'])


if __name__ == '__main__':
    unittest.main()
