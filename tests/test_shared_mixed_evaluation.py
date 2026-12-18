"""Development-only selection, test isolation and report-paired statistics."""
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts/experiments'), str(ROOT / 'src')]
import evaluate_shared_mixed as launch
from analyze_shared_mixed import compare, score_views
from control_shared_mixed import jobs
from train_shared_mixed import ARMS, SEEDS, CFG


def sample_grid():
    return {a: [dict(index=i, epoch=e, lr=lr, eta=eta, per_seed=[
        dict(seed=seed, ap_sum=str(i+e), top1_hits=0) for seed in SEEDS])
        for i, (lr, eta) in enumerate(settings['grid']) for e in range(1, 4)]
        for a, settings in ARMS.items()}


class Development(unittest.TestCase):
    def test_odd_number_of_fresh_models_is_sharded_then_replayed(self):
        runs = {(arm, seed): (None, {}, 'adapter') for arm in ARMS for seed in SEEDS}
        runs['E3', SEEDS[0]] = (None, {}, None)
        with patch.object(launch, 'test_inputs', return_value=([], runs)):
            batches = list(jobs('test'))
        self.assertEqual(len(batches), 2)
        self.assertEqual(len(batches[0]), 28)
        self.assertEqual(set(batches[0]), {(a, s, f'shard{i}') for (a, s), (_, _, m) in runs.items()
                                           if m is not None for i in range(4)})
        self.assertCountEqual([(a, s) for batch in batches for a, s, task in batch if task is None], runs)

    def test_missing_lock_blocks_even_historical_access(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(launch, 'LOCK', Path(temp) / 'missing'), \
             patch.object(launch.base, 'verify_lock') as prior, patch.object(launch, 'read') as read:
            with self.assertRaisesRegex(ValueError, 'freeze'):
                launch.test_inputs()
            prior.assert_not_called()
            read.assert_not_called()

    def test_no_extra_settings_missing_arms_or_seed(self):
        winners = launch.choose(sample_grid())
        self.assertEqual(set(winners), set(ARMS))
        self.assertTrue(all(s['epoch'] == 3 and s['index'] == 1 for s in winners.values()))
        for mutation in ('duplicate', 'missing', 'arm', 'seed', 'eta'):
            grid = sample_grid()
            if mutation == 'duplicate':
                grid['E5'].append(grid['E5'][0])
            if mutation == 'missing':
                grid['E6'].pop()
            if mutation == 'arm':
                del grid['E1']
            if mutation == 'seed':
                grid['E3'][0]['per_seed'].pop()
            if mutation == 'eta':
                grid['E6'][0]['eta'] = 2.
            with self.assertRaises(ValueError):
                launch.choose(grid)

    def test_all_views_maintain_max_head(self):
        files = list('abcdefghijk')
        row = {'gold': ['b', 'k']}
        record = {'status': 'ok', 'order': files, 'ranking': files, 'z': dict.fromkeys(files, 0.),
                  'u': {f: float(f=='b') for f in files[:10]}}
        prior = {f: float(f == 'k') for f in files}
        views = score_views(row, record, prior)
        self.assertEqual(views['secondary']['Top1'], 1)
        self.assertEqual(views['max']['Top1'], 0)
        self.assertTrue(all(m['Recall@10'] == .5 for m in views.values()))
        with self.assertRaises(ValueError):
            score_views(row, dict(record, ranking=files[1:] + files[:1]), prior)
        failure = dict(status='failed', order=[], ranking=[], z={}, u={})
        self.assertTrue(all(not any(m.values()) for m in score_views(row, failure, {}).values()))


class Inference(unittest.TestCase):
    def test_seed_pairing_and_report_denominator(self):
        rows = [dict(repository='P', **{'A_1_MAP@10': a, 'A_2_MAP@10': b,
                                       'B_1_MAP@10': c, 'B_2_MAP@10': d})
                for (a, b, c, d) in [(1., 0., 0., 1.), (1., 1., 0., .5), (0., 0., 0., 0.)]]
        stats = dict(seed=20261217, repetitions=100)
        result = compare(rows, [1, 2], [('A', 'B'), ('B', 'A')], stats)
        ab = result['A-B']
        self.assertEqual(ab['n'], 3)
        self.assertEqual(ab['wins'], 1)
        self.assertEqual(ab['ties'], 2)
        self.assertEqual(ab['delta'], .25)
        self.assertEqual(result['B-A']['delta'], -.25)
        self.assertEqual(ab['per_seed'], {'1': 2/3, '2': -1/6})
        self.assertEqual(ab['p_holm'], min(1, ab['p_two_sided_paired_randomization']*2))
        self.assertEqual(len(CFG['contrasts']), 5)


if __name__ == '__main__':
    unittest.main()
