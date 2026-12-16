"""D1–D4 unit cases use no dataset or GPU."""
import unittest
from scripts.analysis import diagnose_rghr as diag


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.universe = {'pkg/a', 'pkg/b', 'pkg/c', 'pkg/d', 'pkg/e', 'pkg/f'}
        self.graph = {'modules': dict.fromkeys(self.universe),
                      'calls': [['pkg/a', 'u', 'pkg/b', 'v', 1],
                                ['pkg/a', 'u', 'pkg/b', 'v', 2],
                                ['pkg/b', 'w', 'pkg/c', 'x', 3],
                                ['pkg/d', 'x', 'pkg/a', 'u', 4]],
                      'imports': [['pkg/a', 'pkg/e']], 'inherits': [['pkg/b', 'pkg/a']]}
        self.rel = diag.Relations(self.graph, self.universe)

    def test_reachability_is_file_level_and_typed(self):
        n = self.rel.around({'pkg/a'})
        self.assertEqual(n['out'], {'pkg/b'})
        self.assertEqual(n['in'], {'pkg/d'})
        self.assertEqual(n['inherit'], {'pkg/b'})
        self.assertEqual(n['import'], {'pkg/e'})
        self.assertNotIn('pkg/e', n['call'])
        self.assertIn('pkg/c', n['either2'] - n['call'])
        self.assertEqual(self.rel.degree['pkg/b'], 2)

    def test_rank_and_pair_denominators_keep_missing(self):
        gold = {'pkg/a', 'pkg/b', 'absent'}
        ranks = ['pkg/b', 'pkg/a']
        self.assertEqual(diag.groups(ranks, gold)['miss50'], {'absent'})
        self.assertEqual(diag.groups(ranks, gold)['rank2_10'], {'pkg/a'})
        pairs = diag.pair_counts(self.rel, gold, self.universe, ranks)
        self.assertEqual((pairs['n'], pairs['available'], pairs['in'], pairs['out']), (3, 1, 1, 0))

    def test_matched_expected_probability_and_empty_strata(self):
        seeds, gold = {'pkg/a'}, {'pkg/a', 'pkg/b', 'absent'}
        ctrl = diag.matched_controls(self.rel, seeds, gold, self.universe, ['pkg/a', 'pkg/d', 'pkg/e'],
                                     self.rel.around(seeds))
        self.assertEqual(ctrl['wrong50']['matched'], 1)
        self.assertEqual(ctrl['wrong50']['call_positive'], 1)
        self.assertEqual(ctrl['wrong50']['call_null_sum'], .5)
        self.assertEqual(ctrl['all']['call_null_sum'], .25)
        self.assertEqual(ctrl['degree']['matched'], 0)

    def test_seed_self_reach_does_not_count(self):
        paths = ['pkg/a', 'pkg/b', 'pkg/c', 'pkg/d', 'pkg/e', 'pkg/f']
        data = diag.diagnose(({'position': 80}, {'pkg/a', 'pkg/b'}, self.universe, {'B': paths}),
                             self.graph)
        self.assertEqual(data['D3']['B/3/rank2_10']['available_nonseed'], 0)
        self.assertEqual(data['D3']['B/3/rank2_10']['either2'], 0)

    def test_inventory_mismatch_is_an_error(self):
        with self.assertRaises(ValueError):
            diag.Relations(self.graph, self.universe - {'pkg/f'})

    def test_path_marker(self):
        self.assertTrue(diag.test_file('a/tests/foo.py'))
        self.assertTrue(diag.test_file('a/b_test.py'))
        self.assertFalse(diag.test_file('a/testimony.py'))


class StatisticsTests(unittest.TestCase):
    def test_common_success_and_mean_over_seeds(self):
        from scripts.analysis.rghr_statistics import contrast
        samples = [{'position': 1, 'dataset_row': 0, 'repository': 'p', 'issue_id': 1,
                    'before_fix_sha': 'original', 'gold': {'goal'}, 'linked': True,
                    'base': {'ABC': [['miss'], ['miss']]}, 'new': {'ABC': [['goal'], []]}},
                   {'position': 2, 'dataset_row': 1, 'repository': 'q', 'issue_id': 2,
                    'before_fix_sha': 'another', 'gold': {'g', 'absent'}, 'linked': False,
                    'base': {'ABC': [['g'], ['g']]}, 'new': {'ABC': [['g'], ['g']]}}]
        r = contrast(samples, 'base', 'new', 'ABC', {'seed': 20261215, 'repetitions': 40})
        self.assertEqual(r['delta'], .25)
        self.assertEqual(r['groups']['common_success']['n'], 1)
        self.assertEqual(r['groups']['multi']['method']['Recall@50'], .5)
        self.assertEqual(r['failed']['new'], [1])
        self.assertEqual(r['delta_without_largest_gain'], 0.)

    def test_holm_uses_monotone_adjustment(self):
        from scripts.analysis.rghr_statistics import holm
        tests = [{'p_two_sided_paired_randomization': p} for p in [.05, .01, .011]]
        holm(tests)
        self.assertEqual([r['p_holm'] for r in tests], [.05, .03, .03])

    def test_invalid_predictions(self):
        from scripts.analysis.rghr_statistics import checked
        for order, status in [([], 'ok'), (['ok'], 'failed'), (['f'] * 2, 'ok'), ([], 'pending')]:
            with self.assertRaises(ValueError):
                checked(order, status)
