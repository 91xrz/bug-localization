import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from bug_localization.rghr_graph import (
    MODULE, SCHEMA, contains, graph_path, load_graph, parse_source, resolve_snapshot,
)


def graph(files):
    return resolve_snapshot({path: parse_source(text.encode()) for path, text in files.items()})


class PythonGraphTests(unittest.TestCase):
    def test_alias_relative_import_reexport_and_call_line(self):
        g = graph({'src/p/__init__.py': 'from .core import do as run\n',
                   'src/p/core.py': 'def do():\n    "work"\n    return 1\n',
                   'src/p/ui/view.py': 'from .. import run as invoke\ndef handle():\n    return invoke()\n',
                   'src/p/app.py': 'import p.core as dep\ndep.do()\n',
                   'lib/other/core.py': 'def do(): pass\n'})
        self.assertEqual(g['calls'], [('src/p/app.py', MODULE, 'src/p/core.py', 'do', 2),
                                      ('src/p/ui/view.py', 'handle', 'src/p/core.py', 'do', 3)])
        self.assertIn(('src/p/ui/view.py', 'src/p/__init__.py'), g['imports'])
        self.assertEqual(g['symbols']['src/p/core.py'], [['do', 1, 3, 'def do():', 'work']])
        self.assertIn(('src/p/core.py', MODULE, 'do'), list(contains(g)))

    def test_subclass_constructor_super_and_local_calls(self):
        g = graph({'p/view.py': 'from .base import Parent as P\nclass Child(P):\n'
                   '    def start(self):\n        self.send()\n        super().send()\n'
                   '        self.local()\n    def local(self): pass\nP()\n',
                   'p/base.py': 'class Parent:\n    def send(self): pass\n'})
        self.assertEqual(g['inherits'], [('p/view.py', 'p/base.py')])
        self.assertEqual(g['class_bases'], [['p/view.py', 'Child', 'p/base.py', 'Parent']])
        self.assertEqual(len(g['calls']), 3)
        self.assertIn(('p/view.py', MODULE, 'p/base.py', 'Parent', 8), g['calls'])
        self.assertIn(('p/view.py', 'Child.start', 'p/view.py', 'Child.local', 6), g['local_calls'])
        self.assertIn(('p/view.py', 'Child', 'Child.start'), list(contains(g)))

    def test_ambiguous_or_unrelated_receiver_does_not_resolve(self):
        g = graph({'a.py': 'def target(): pass',
                   'b.py': 'def target(): pass',
                   'ui.py': 'from a import target\nfrom b import target\n'
                   'target()\nclient.target()\ngetattr(client, "target")()\n'})
        self.assertFalse(g['calls'])
        self.assertEqual(g['resolution_counts']['dynamic_expression'], 1)
        self.assertEqual(set(g['imports']), {('ui.py', 'a.py'), ('ui.py', 'b.py')})

    def test_function_argument_and_assignment_shadow_import(self):
        g = graph({'a.py': 'def run(): pass',
                   'ui.py': 'from a import run\ndef f(run): run()\ndef g():\n    run = other\n    run()\n'
                   'def h(): run()\n'})
        self.assertEqual(g['calls'], [('ui.py', 'h', 'a.py', 'run', 6)])

    def test_source_hash_reuse_does_not_bind_future_symbols(self):
        fact = parse_source(b'from a import run\nrun()')
        before = resolve_snapshot({'ui.py': fact, 'a.py': parse_source(b'def other(): pass')})
        later = resolve_snapshot({'ui.py': fact, 'a.py': parse_source(b'def run(): pass')})
        self.assertFalse(before['calls'])
        self.assertEqual(len(later['calls']), 1)
        self.assertEqual(before['imports'], later['imports'])

    def test_bom_parse_failure_retains_candidate(self):
        g = graph({'a.py': '\ufeffdef 运行(): return 1', 'bad.py': 'def invalid(: pass'})
        self.assertEqual(g['symbols']['a.py'][0][3], 'def 运行():')
        self.assertIn('bad.py', g['modules'])
        self.assertEqual(g['parse_errors'], {'bad.py': 'SyntaxError'})

    def test_checksum_and_position_guard(self):
        with tempfile.TemporaryDirectory() as where:
            path = graph_path(5, where)
            data = gzip.compress(json.dumps({'schema': SCHEMA, 'position': 5}).encode())
            path.write_bytes(data)
            path.with_suffix('.sha256').write_text(hashlib.sha256(data).hexdigest())
            self.assertEqual(load_graph(5, where)['position'], 5)
            path.write_bytes(data + b'X')
            with self.assertRaisesRegex(ValueError, 'checksum'):
                load_graph(5, where)


if __name__ == '__main__':
    unittest.main()
