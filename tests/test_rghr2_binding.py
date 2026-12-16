"""Independent fixtures for cross-file binding, branch interpretation and ranking protection."""
import unittest
from types import SimpleNamespace

import numpy as np

from bug_localization.rghr2_binding import align, extract, resolve_edge
from bug_localization.rghr2_literals import classify
from bug_localization.rghr2_guard import band
from bug_localization.rghr2_transfer import combine


def resolve(call, implementation, target='go', unique=True):
    return resolve_edge(extract(call.encode()), extract(implementation.encode()),
                        '<module>', target, 1, unique=unique)


class BindingTests(unittest.TestCase):
    def test_positional_keyword_and_default(self):
        code = 'def go(a, /, b=None, *, c): return a, b, c'
        result, why = resolve("go(0, c='abc')", code)
        self.assertEqual(why, 'bound')
        self.assertEqual(result[-1], {'a': ['pos', '0'], 'c': ['kw', "'abc'"]})
        self.assertEqual(resolve('go(a=1, c=2)', code)[1], 'keyword')
        self.assertEqual(resolve('go(1)', code)[1], 'required')
        self.assertEqual(resolve('go(1, 2, b=3, c=4)', code)[1], 'duplicate')

    def test_opaque_and_ambiguous(self):
        code = 'def go(x): return x'
        for call in ('go(*things)', 'go(**kw)'):
            self.assertEqual(resolve(call, code)[1], 'unpacking')
        for call in ('go(x); go(x)', 'go(inner(x))'):
            self.assertEqual(resolve(call, code)[1], 'ambiguous_site')
        self.assertEqual(resolve('go(x)', code, unique=False)[1], 'ambiguous_site')
        self.assertEqual(resolve('go(x)', '@wrapper\n'+code)[1], 'decorator')
        self.assertEqual(resolve('go(x)', code+'\n'+code)[1], 'no_function')

    def test_receivers(self):
        cls = ('class C:\n def __init__(self, item): pass\n def use(self, item): pass\n'
               ' @classmethod\n def make(cls, item): pass\n @staticmethod\n def stat(item): pass')
        for call, target in [('C(3)', 'C'), ('C.make(3)', 'C.make'), ('C.stat(3)', 'C.stat')]:
            result, why = resolve(call, cls, target)
            self.assertEqual((why, result[-1]), ('bound', {'item': ['pos', '3']}))
        self.assertEqual(resolve('unknown.use(x)', cls, 'C.use')[1], 'receiver')

    def test_no_use_after_overwrite_or_nested_def(self):
        code = 'def go(x):\n def inner(): return x\n x = 4\n if x: raise ValueError(x)'
        (_, _, fn, args), _ = resolve('go(5)', code)
        self.assertEqual(align(fn, args, set(), set()), ({}, [], [], {}))

    def test_multi_line_site_and_exception_guard(self):
        code = 'def go(mode):\n if mode != "ok":\n  raise ValueError(mode)\n return mode'
        (site, _, fn, args), _ = resolve("go(\n mode=invalid_mode,\n)", code)
        self.assertEqual(site['end'], 3)
        uses, guards, events, hit = align(fn, args, {'invalid_mode'}, {'mode'})
        self.assertEqual(uses['mode'], [2, 3, 4])
        self.assertEqual(guards[0][:2], (2, ['mode']))
        self.assertEqual(events[0][0:2], [3, 'ValueError'])
        self.assertEqual(events[0][3:5], [2, ['mode']])
        self.assertEqual(hit['mode'], [['invalid_mode'], ['mode']])

    def test_branch_obligations(self):
        code = ('def go(x, enabled):\n if enabled:\n  if x is None: return\n'
                '  else: raise ValueError(x)\n assert x in (1, 2)')
        (_, _, fn, args), _ = resolve('go(3, True)', code)
        outer, assertion = fn['errors']
        self.assertEqual(classify(outer[-1], args), 'consistent')
        self.assertEqual(classify(assertion[-1], args), 'consistent')
        args['x'][1] = 'None'
        self.assertEqual(classify(outer[-1], args), 'conflict')
        args['x'][1] = '1'
        self.assertEqual(classify(assertion[-1], args), 'conflict')
        args['enabled'][1] = 'lookup()'
        self.assertEqual(classify(outer[-1], args), 'unknown')

    def test_bounded_literals_and_swapped_arguments(self):
        conditions = [[2, ['x', 'y'], 'x < 0 and y is not None']]
        self.assertEqual(classify(conditions, {'x': ['pos', '-1'], 'y': ['pos', '3']}), 'consistent')
        self.assertEqual(classify(conditions, {'x': ['pos', '3'], 'y': ['pos', '-1']}), 'conflict')
        for value in ('dangerous_call()', '1 + 2', 'a.b', '0' * 160):
            self.assertEqual(classify([[1, ['x'], 'x == 0']], {'x': ['pos', value]}), 'unknown')
        self.assertEqual(classify([], {}), 'unknown')


class ScoreTests(unittest.TestCase):
    def test_band_preserves_sets_scores_and_ties(self):
        for n in (1, 6, 10, 30, 50):
            h = np.linspace(1., 0., num=n)
            scores = band(h, h[::-1])
            np.testing.assert_array_equal(np.sort(scores), np.sort(h))
            self.assertEqual(set(np.argsort(-scores)[:10]), set(range(min(10, n))))
            np.testing.assert_array_equal(band(h, np.zeros(n)), h)

    def test_signal_locality_and_fallback(self):
        r = SimpleNamespace(head=np.array([1., .7, .3]), tests=np.array([True, False, False]))
        d = dict(paths=['test_a', 'b', 'c'], rows=[], top_edges=[], explicit=[False]*3, f=[.6]*3, l=[.7]*3, weight=[0.]*3)
        trace = {'strength': {'Exact': [0., 0., 0.]}}
        scores, _ = combine(r, d, trace)
        np.testing.assert_array_equal(scores['Trace'], scores['B0'])
        np.testing.assert_array_equal(scores['P90_Trace'], scores['P90'])
        d['top_edges'] = [(0, 1)]
        trace['strength']['Exact'][1] = .4
        result, _ = combine(r, d, trace)
        np.testing.assert_allclose(result['Trace'], [1., .875, .3])
        np.testing.assert_allclose(result['P90_Trace'], [.1, .875, .3])
        np.testing.assert_allclose(result['P90_halfEdge'], [.1, .825, .3])
