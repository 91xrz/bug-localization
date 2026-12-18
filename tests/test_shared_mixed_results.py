"""Recheck published paired results from the small tables, without a local model or GPU."""
import csv
from fractions import Fraction
import hashlib
import json
from pathlib import Path
from statistics import mean
import unittest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / 'docs/shared-lora-mixed'
CONFIG = json.loads((ROOT / 'configs/experiments/shared_lora_mixed_v1.json').read_bytes())
ARMS, SEEDS = list(CONFIG['arms']), list(map(str, CONFIG['seeds']))


def rows(name):
    with (DOCS / (name + '.csv')).open() as src:
        return list(csv.DictReader(src))


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.receipt = json.loads((DOCS / 'receipts.json').read_bytes())

    def test_inventory(self):
        self.assertEqual(self.receipt['id'], CONFIG['id'])
        self.assertEqual(len(self.receipt['models']), 8)
        self.assertEqual(len(self.receipt['tables']), 10)
        self.assertEqual(hashlib.sha256((DOCS / 'intervals.svg').read_bytes()).hexdigest(),
                         self.receipt['figure_sha256'])
        for filename, checksum in self.receipt['tables'].items():
            self.assertEqual(hashlib.sha256((DOCS / filename).read_bytes()).hexdigest(), checksum)

    def test_balanced_grid_and_common_winner(self):
        trials = rows('selection')
        self.assertEqual(len(trials), 48)
        for arm in ARMS:
            settings = {}
            for r in trials:
                if r['arm'] == arm:
                    key = (float(r['lr']), float(r['eta']), int(r['epoch']))
                    settings.setdefault(key, []).append(r)
            self.assertEqual(set(settings), {(lr, eta, epoch) for lr, eta in CONFIG['arms'][arm]['grid']
                                              for epoch in (1, 2, 3)})
            def key(x):
                lr, eta, epoch = x
                return (sum(Fraction(v['ap_sum']) for v in settings[x]),
                        sum(int(v['top1_hits']) for v in settings[x]), -epoch, -lr, -eta)
            chosen = max(settings, key=key)
            self.assertEqual(self.receipt['selected'][arm], dict(zip(['lr', 'eta', 'epoch'], chosen)))
            for k, pair in settings.items():
                self.assertEqual([r['seed'] for r in pair], SEEDS)
                for r in pair:
                    self.assertAlmostEqual(float(Fraction(r['ap_sum']) / 400), float(r['MAP@10']))
                    self.assertEqual(int(r['selected']), int(k == chosen))
                    if k == chosen:
                        name = f"{arm}_{r['seed']}"
                        self.assertEqual(r['adapter'], self.receipt['models'][name]['adapter'])

    def test_seed_averages_full_denominators_and_paired_differences(self):
        cohorts = set()
        for split, n in [('validation', 400), ('test', 1294)]:
            samples = rows(split+'-cases')
            positions = {r['position'] for r in samples}
            self.assertEqual(len(positions), n)
            self.assertEqual(len(samples), n)
            self.assertFalse(cohorts.intersection(positions))
            cohorts.update(positions)
            failures = [r for r in samples if r['status'] == 'failed']
            self.assertEqual([r['position'] for r in failures], [] if split == 'validation' else ['1274'])
            scores = {(r['arm'], r['seed'], r['view']): r for r in rows(split+'-scores')}
            self.assertEqual(len(scores), 36)
            for a in ARMS:
                for view in ('primary', 'max', 'secondary'):
                    for metric in ('MAP@10', 'MRR@10', 'Top1', 'Top5', 'Top10', 'Recall@10'):
                        values = [float(scores[a, s, view][metric]) for s in SEEDS]
                        self.assertAlmostEqual(mean(values), float(scores[a, 'mean', view][metric]))
                        if view != 'primary' and metric != 'MAP@10':
                            continue
                        for s, value in zip(SEEDS, values, strict=True):
                            key = f'{a}_{s}_' + ('' if view == 'primary' else view + '_') + metric
                            self.assertAlmostEqual(value, mean(float(r[key]) for r in samples))
                            self.assertTrue(all(float(r[key]) == 0 for r in failures))
            pairs = rows(split+'-paired')
            self.assertEqual([r['contrast'] for r in pairs], ['-'.join(x) for x in CONFIG['contrasts']])
            expected = 0.
            for i, r in enumerate(sorted(pairs, key=lambda v: float(v['p']))):
                expected = min(1., max(expected, (len(pairs) - i)*float(r['p'])))
                self.assertAlmostEqual(float(r['holm']), expected)
                a, b = r['contrast'].split('-')
                deltas = [mean(float(s[f'{a}_{k}_MAP@10']) - float(s[f'{b}_{k}_MAP@10'])
                               for k in SEEDS) for s in samples]
                self.assertAlmostEqual(mean(deltas), float(r['delta']))
                self.assertEqual(sum(int(r[k]) for k in ('wins', 'ties', 'losses')), n)
                self.assertEqual(sum(d > 1e-12 for d in deltas), int(r['wins']))
                self.assertEqual(sum(d < -1e-12 for d in deltas), int(r['losses']))
                self.assertTrue(0 <= float(r['p']) <= float(r['holm']) <= 1)

    def test_masked_pairs_and_matched_grid(self):
        calibration = {r['group']: r for r in rows('calibration')}
        self.assertAlmostEqual(float(calibration['all']['mean_kd']), 1.)
        self.assertEqual(int(calibration['masked']['pairs']), 607)
        fit = rows('fit')
        self.assertEqual(len(fit), 24)
        for r in fit:
            self.assertEqual(r['pairs'], calibration[r['teacher']]['pairs'])
            self.assertAlmostEqual(int(r['correct'])/int(r['pairs']), float(r['accuracy']))
        matched = rows('matched')
        self.assertEqual(len(matched), 18)
        for row in matched:
            self.assertAlmostEqual(float(row['delta']), float(row['E6'])-float(row['E5']))


if __name__ == '__main__':
    unittest.main()
