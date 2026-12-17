"""The tracked SWE protocol is usable without the dataset, models or results directory."""
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from bug_localization.swe_protocol import CONFIG, FIELDS, ROOT, SWEProtocol, score_ranking


def successful(report):
    values = {field: 1 for field in FIELDS.values()}
    return dict(report, status='ok', metrics=dict(values, k=10))


class FrozenSWE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = SWEProtocol()

    def test_exact_membership_and_label_free_projection(self):
        cfg = self.protocol.config
        self.assertEqual(cfg['split_counts'], {'train': 600, 'validation': 400, 'test': 1294})
        self.assertEqual(cfg['metrics'], list(FIELDS))
        self.assertEqual(cfg['blranker_seeds'], [20261203, 20261204])
        # Independent recorded SHA256s from the RGHR reference selections.
        reference = json.loads((ROOT / 'docs/rghr/v3/reference.json').read_bytes())['selection']
        reference['test'] = '0b0bba343e4cdb15cc8f87ffd989327f0f1291c4c10c34b097f00d4149484a99'
        rows = []
        for split, count in self.protocol.counts.items():
            reports = self.protocol.reports(split)
            raw = (json.dumps(reports, separators=(',', ':')) + '\n').encode()
            self.assertEqual(hashlib.sha256(raw).hexdigest(), reference[split])
            self.assertEqual(len(reports), count)
            rows.extend(r['dataset_row'] for r in reports)
        self.assertEqual(sorted(rows), list(range(2294)))
        self.assertIn(1274, cfg['positions']['test'])
        with self.assertRaises(ValueError):
            self.protocol.reports('all')

    def test_reject_same_size_swap_and_source_drift(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            selection = Path(self.protocol.config['selection'])
            for path in (CONFIG, selection):
                (root / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, root / path)
            self.assertEqual(SWEProtocol(root).counts, self.protocol.counts)
            cfg = json.loads((root / CONFIG).read_bytes())
            positions = cfg['positions']
            positions['train'][0], positions['test'][0] = positions['test'][0], positions['train'][0]
            (root / CONFIG).write_text(json.dumps(cfg))
            with self.assertRaisesRegex(ValueError, 'changed'):
                SWEProtocol(root)
            shutil.copyfile(ROOT / CONFIG, root / CONFIG)
            (root / selection).write_text('{}')
            with self.assertRaisesRegex(ValueError, 'changed'):
                SWEProtocol(root)

    def test_local_manifest_round_trip_and_full_denominator(self):
        manifest = self.protocol.selection_manifest('validation')
        samples = manifest['samples']
        self.assertEqual([r['position'] for r in samples], list(range(1, 401)))
        self.assertEqual([r['dataset_row'] + 1 for r in samples], manifest['full_positions'])
        sha = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()
        self.assertEqual(sha, manifest['selection_sha256'])
        rows = [successful(r) for r in samples]
        rows[1] = dict(samples[1], status='ok', gold=['changed.py'], ranking=[])
        with self.assertRaisesRegex(ValueError, 'labels'):
            self.protocol.summarize('validation', rows)
        # Global position 3 is the first validation case. Duplicate predictions count once.
        gold = ['astropy/modeling/physical_models.py']
        rows[0] = dict(samples[0], status='ok', gold=gold, ranking=['x', 'x', *gold])
        rows[1] = dict(samples[1], status='failed')
        result = self.protocol.summarize('validation', rows[::-1])
        self.assertEqual((result['reports'], result['successful'], result['failed']), (400, 399, 1))
        self.assertEqual(result['metrics']['MAP@10'], 398.5 / 400)
        self.assertEqual(result['metrics']['Top1'], 398 / 400)
        rows[0]['position'] = 3
        with self.assertRaisesRegex(ValueError, 'position'):
            self.protocol.summarize('validation', rows)

    def test_project_full_run_and_reject_incomplete_or_different_reports(self):
        records = [successful(row) for s in self.protocol.counts for row in self.protocol.reports(s)]
        test = records[1000:]
        test[0]['status'] = 'failed'
        del test[0]['metrics']
        self.assertEqual(self.protocol.summarize('test', records), self.protocol.summarize('test', test))
        self.assertEqual(self.protocol.summarize('test', records)['metrics']['MAP@10'], 1293 / 1294)
        # The full run can withhold test scores while the validation split is evaluated.
        hidden = [dict(r, metrics=None) for r in test]
        self.assertEqual(self.protocol.summarize('validation', records[:1000] + hidden),
                         self.protocol.summarize('validation', records[600:1000]))
        for invalid in (test[:-1], test[1:] + [records[0]], test[1:] + [test[1]],
                        [dict(test[0], status='pending')] + test[1:],
                        [dict(test[0], before_fix_sha='changed')] + test[1:],
                        [dict(test[0], query_sha256='changed')] + test[1:]):
            with self.assertRaises(ValueError):
                self.protocol.summarize('test', invalid)

    def test_unfinished_or_inconsistent_scores(self):
        rows = [successful(r) for r in self.protocol.reports('train')]
        for change in ({'k': 5}, {'average_precision_at_k': float('nan')}, {'top_5': 0},
                       {'reciprocal_rank_at_k': 0}, {'recall_at_k': 0}):
            bad = dict(rows[0], metrics={**rows[0]['metrics'], **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.protocol.summarize('train', [bad] + rows[1:])
        for status in ('pending', 'infrastructure_error', 'failed'):
            with self.assertRaises(ValueError):
                score_ranking(status, ['a'], ['a'])
        self.assertEqual(score_ranking('ok', [], ['a']), score_ranking('failed', [], ['a']))
        self.assertEqual(score_ranking('ok', ['a'], ['a', 'absent'])['MAP@10'], .5)
