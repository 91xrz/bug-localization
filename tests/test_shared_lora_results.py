"""Recalculate the public shared-LoRA tables without locally installed checkpoints."""
import csv
import json
from pathlib import Path
from statistics import mean
import unittest

from bug_localization.swe_protocol import SWEProtocol


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'docs/shared-lora'


def rows(name):
    with (TABLES / name).open(encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


class SharedLoraResults(unittest.TestCase):
    def test_fixed_reports_and_scores(self):
        cases = rows('cases.csv')
        config = json.loads((ROOT / 'configs/baselines/shared_lora_distillation_v1.json').read_bytes())
        swe = SWEProtocol()
        for report, case in zip(swe.reports('test'), cases, strict=True):
            for field in ('dataset_row', 'position', 'issue_id', 'repository'):
                self.assertEqual(str(report[field]), case[field])
            self.assertEqual(case['E2_Top10'], case['E3_Top10'])
            self.assertEqual(case['E2_Recall@10'], case['E3_Recall@10'])
        self.assertEqual([r['position'] for r in cases if r['status'] != 'ok'], ['1274'])
        table = rows('scores.csv')
        self.assertEqual([r['arm'] for r in table], list(config['arms']))
        for line in table:
            for key in swe.config['metrics']:
                col = line['arm'] + '_' + key
                self.assertAlmostEqual(mean(float(c[col]) for c in cases), float(line[key]), places=14)
                self.assertEqual(sum(float(c[col]) for c in cases if c['status'] != 'ok'), 0.)

    def test_locked_seed_and_checkpoints(self):
        selection = rows('selection.csv')
        config = json.loads((ROOT / 'configs/baselines/shared_lora_distillation_v1.json').read_bytes())
        self.assertEqual(config['arms']['E3'], ['kd', 'kd'])
        self.assertEqual(config['arms']['E2'], ['kd', 'base'])
        for role, count in [('kd', 12), ('label', 6)]:
            choices = [r for r in selection if r['role'] == role]
            self.assertEqual(len(choices), count)
            best = max(choices, key=lambda c: (float(c['MAP@10']), float(c['Top1']),
                       -int(c['epoch']), -float(c['lr']), -int(c['seed'])))
            self.assertEqual([r for r in choices if r['selected'] == '1'], [best])
            self.assertEqual(int(best['seed']), config['seed'])
            self.assertEqual(config['checkpoints'][role], dict(epoch=int(best['epoch']),
                                                             learning_rate=float(best['lr'])))
        self.assertEqual({int(r['seed']) for r in selection if r['role'] == 'label'}, {config['seed']})

    def test_six_paired_comparisons(self):
        cases = rows('cases.csv')
        config = json.loads((ROOT / 'configs/experiments/shared_lora_distillation_v1.json').read_bytes())
        comparisons = rows('paired.csv')
        self.assertEqual([r['contrast'] for r in comparisons], ['-'.join(c) for c in config['contrasts']])
        previous = 0.
        for i, row in enumerate(sorted(comparisons, key=lambda c: float(c['p']))):
            a, b = row['contrast'].split('-')
            delta = [float(c[a+'_MAP@10']) - float(c[b+'_MAP@10']) for c in cases]
            self.assertAlmostEqual(mean(delta), float(row['delta']), places=14)
            self.assertEqual(sum(d > 1e-12 for d in delta), int(row['wins']))
            self.assertEqual(sum(d < -1e-12 for d in delta), int(row['losses']))
            self.assertEqual(sum(abs(d) <= 1e-12 for d in delta), int(row['ties']))
            previous = min(1., max(previous, (len(comparisons) - i) * float(row['p'])))
            self.assertAlmostEqual(float(row['holm']), previous, places=14)


if __name__ == '__main__':
    unittest.main()
