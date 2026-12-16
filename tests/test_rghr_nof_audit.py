import math
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts/analysis'))
from audit_rghr_nof import affine, compare, file_max, is_test, metrics, reproduce, signals


class IndependentNoFAudit(unittest.TestCase):
    def test_test_role_is_segment_aware(self):
        for path in ('A/TeSt/testapp.py', 'tests/other.py', 'testing/bar.py', 'test_foo.py', 'bar_test.py'):
            self.assertTrue(is_test(path))
        for path in ('contest/contest.py', 'testable.py', 'tests.py', 'package/conftest.py'):
            self.assertFalse(is_test(path))

    def test_file_max_and_constant_logic(self):
        idx = np.asarray([[1, 1, 3], [0, 1, 7], [1, 4, 9]])
        scores = np.zeros((3, 5))
        scores[:, 0] = [.2, .3, .8]
        scores[:, 3] = [.9, .3, .2]
        q, l = file_max(['aa', 'bb'], idx, scores)
        self.assertEqual(q.tolist(), [.3, .8])
        self.assertEqual(l, {'aa': 0, 'bb': 1})
        scores[:, 3] = .7
        self.assertEqual(file_max(['aa', 'bb'], idx, scores)[1], {'aa': 0, 'bb': 0})
        with self.assertRaises(ValueError):
            file_max(['aa', 'bb', 'cc'], idx, scores)

    def test_deduplicated_degree_and_lowest_outdegree_caller(self):
        paths = ['impl.py', 'other.py', 'src.py', 'tests/a.py']
        edges = [('src.py', 'x', target, 'y', line) for target in paths[:2] for line in (4, 5)]
        edges.append(('tests/a.py', 'call', 'impl.py', 'y', 1))
        data, stats, witness = signals(paths, edges, dict.fromkeys(paths, .6))
        self.assertAlmostEqual(data['impl.py']['NoF'], .6 / math.sqrt(1 + math.log(2)))
        self.assertAlmostEqual(data['impl.py']['prod_sources'], .6 / math.sqrt(1 + 2*math.log(2)))
        self.assertEqual(stats['test_winner_required'], 1)
        self.assertEqual(witness[0][:5], ['impl.py', 'tests/a.py', 1, 1, 2])
        self.assertEqual(data['src.py']['NoF'], 0.)
        with self.assertRaises(ValueError):
            signals(paths, [('missing', 'x', 'impl.py', 'y', 4)], dict.fromkeys(paths, .6))

    def test_no_replacement_even_when_caller_is_outside_top_50(self):
        paths = ['tests/t.py'] + [f'p{i}.py' for i in range(50)]
        b = [dict(file_path=p, rank=i+1, score=1.-i/100) for i, p in enumerate(paths)]
        a = [dict(file_path=p, rank=i+1, score=1.-i/100) for i, p in enumerate(paths[::-1])]
        source = dict(a=a, b=b, anchor=dict.fromkeys(paths, 0.))
        evidence, coverage, _ = signals(paths, [(paths[50], 'x', paths[49], 'y', 1)], dict.fromkeys(paths, 1.))
        output = reproduce(source, evidence)
        self.assertEqual(coverage['all_winners_outside'], 1)
        self.assertEqual(set(output['NoF']['B']), set(paths[:50]))
        self.assertEqual(output['NoF']['B'][0], paths[1])
        self.assertLess(output['NoF']['B'].index(paths[49]), 49)
        compare(output['zero'], output['B0'], 'zero')
        with self.assertRaises(ValueError):
            compare(output['P90'], output['B0'], 'role')

    def test_original_ties_and_full_denominator(self):
        self.assertEqual(affine(.5, .5, .5), 0.)
        paths = ['z.py', 'a.py', 'm.py']
        rows = [dict(rank=i+1, file_path=p, score=.5) for i, p in enumerate(paths)]
        evidence, _, _ = signals(paths, [], dict.fromkeys(paths, .5))
        all_ties = reproduce(dict(a=rows, b=rows, anchor=dict.fromkeys(paths, 0.)), evidence)
        self.assertEqual(all_ties['NoF']['B'], paths)
        self.assertEqual(all_ties['NoF']['AB'], paths)
        result = metrics(paths, {'z.py', 'm.py', 'missing.py'})
        self.assertAlmostEqual(result['MAP'], (1+2/3)/3)
        self.assertEqual(result['Recall50'], 2/3)


if __name__ == '__main__':
    unittest.main()
