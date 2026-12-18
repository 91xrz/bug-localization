"""The one-seed ABC baseline can be checked without downloaded models or experiment outputs."""
import csv
from fractions import Fraction
import json
from pathlib import Path
from statistics import mean
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts/experiments')]
from bug_localization.frozen_abc import best_seed, prepare_abc, validate_c
import run_current_abc as abc
import run_current_reranking as rerank

DOCS = ROOT / 'docs/shared-lora-mixed'


def table(path):
    with (DOCS / path).open() as stream:
        return list(csv.DictReader(stream))


def sample():
    # Same inventory, deliberately different A/Q0 winners and an excluded test file.
    scores = {'lib.py': [['a', .8, .1], ['b', .2, .6], ['c', .2, .5], ['d', .1, .3]],
              'core.py': [['e', .6, .8]], 'tests/test_lib.py': [['t', .95, .99]]}
    docs = [dict(file_path=p, chunk_id=k, embedding_text=k) for p in scores for k, *_ in scores[p]]
    return dict(report='Test the library', query='Test the library', status='ok', scores=scores,
                symbols={'lib.py': [], 'core.py': []}, documents=docs[::-1])


class Pipeline(unittest.TestCase):
    def test_raw_scores_rebuild_union_and_select_a_then_q0(self):
        got = prepare_abc(sample())
        self.assertEqual(got['A'], ['tests/test_lib.py', 'lib.py', 'core.py'])
        self.assertEqual(got['B'], ['core.py', 'lib.py'])
        self.assertEqual(got['paths'], ['core.py', 'lib.py'])
        self.assertEqual([d['chunk_id'] for d in got['documents']], list('eabc'))
        self.assertEqual(got['prior']['core.py'], .5)
        self.assertAlmostEqual(got['prior']['lib.py'], .5*(.8-.6)/(.95-.6))

    def test_failed_generation_retains_a_only(self):
        source = dict(status='failed', scores={'p.py': [['x', .8]]}, documents=[])
        got = prepare_abc(source)
        self.assertEqual(got['A'], ['p.py'])
        self.assertEqual(got['B'], [])
        with patch.object(abc, 'load_model', side_effect=AssertionError('unexpected model call')):
            self.assertEqual(abc.infer(got, 'cpu')['ranking'], [])

    def test_reject_incomplete_evidence(self):
        for error in ('missing', 'wrong_file', 'duplicate', 'nan', 'absent_view'):
            value = sample()
            if error == 'missing':
                value['documents'].pop()
            elif error == 'wrong_file':
                value['documents'][-1]['file_path'] = 'core.py'
            elif error == 'duplicate':
                value['documents'].append(value['documents'][0])
            elif error == 'nan':
                value['scores']['lib.py'][0][1] = float('nan')
            elif error == 'absent_view':
                value['scores']['lib.py'][0].pop()
            with self.subTest(error=error), self.assertRaises(ValueError):
                prepare_abc(value)

    def test_no_test_files_invalid_priors_or_extra_chunks(self):
        inp = prepare_abc(sample())
        for changed in (dict(paths=['test_foo.py']), dict(prior={'core.py': 2., 'lib.py': 0.}),
                        dict(query=''), dict(status='failed'), dict(documents=inp['documents'][1:])):
            with self.assertRaises(ValueError):
                validate_c(dict(inp, **changed))

    def test_default_c_entry_and_legacy_are_separate(self):
        with patch.object(abc, 'main') as run, patch.object(sys, 'argv', ['run', '--check-only']):
            rerank.main()
            run.assert_called_once_with(['--check-only'])
        with patch.object(abc, 'main') as run, patch.object(sys, 'argv', ['run', '--input-json', 'in',
                                                                         '--output', 'out']):
            rerank.main()
            self.assertEqual(run.call_args.args[0][:2], ['--prepared-json', 'in'])
        with patch.object(abc, 'main') as run, patch.object(sys, 'argv', ['run', '--seed', '20261204',
                   '--check-only']), patch('sys.stderr'), self.assertRaises(SystemExit):
            rerank.main()
        run.assert_not_called()


class Baseline(unittest.TestCase):
    def test_exact_development_only_selection(self):
        left = dict(seed=1, ap_sum='42', top1_hits=40, test=1.)
        right = dict(seed=2, ap_sum=str(Fraction(42) + Fraction(1, 10**20)), top1_hits=10, test=0.)
        self.assertEqual(best_seed({'per_seed': [left, right]}), right)
        self.assertEqual(best_seed({'per_seed': [dict(left, seed=2), left]}), left)
        self.assertRaises(ValueError, best_seed, {'per_seed': [left, left]})

    def test_registered_single_adapter_matches_development_receipt(self):
        cfg = abc.registration()
        self.assertEqual(cfg['id'], 'hyrer_abc_e5_v1')
        c = cfg['C']
        self.assertEqual((c['arm'], c['seed'], c['eta'], c['learning_rate'], c['epoch']),
                         ('E5', 20261203, .125, 5e-5, 3))
        trials = [r for r in table('selection.csv') if r['arm'] == 'E5' and r['selected'] == '1']
        self.assertEqual(len(trials), 2)
        chosen = max(trials, key=lambda v: (Fraction(v['ap_sum']), int(v['top1_hits']), -int(v['seed'])))
        self.assertEqual(int(chosen['seed']), c['seed'])
        self.assertEqual(chosen['adapter'], c['adapter_sha256'])
        meta = json.loads((DOCS / 'receipts.json').read_bytes())
        self.assertEqual(meta['selection_sha256'], c['selection_sha256'])
        self.assertEqual(meta['models']['E5_20261203']['adapter'], c['adapter_sha256'])
        self.assertTrue(c['shared_adapter'])
        self.assertEqual(c['fusion'], {'head': 10, 'joint_weight': .25, 'prior_weight': 4.})
        self.assertEqual(len(cfg['models_sha256']), 20)
        self.assertEqual(cfg['B']['id'], 'union_plain_clip_v1')
        self.assertEqual((cfg['B']['alpha'], cfg['B']['gamma']), (.5, .5))

    def test_published_metrics_are_single_seed_and_include_failure(self):
        cfg = abc.registration()
        for split, n in [('validation', 400), ('test', 1294)]:
            rows = table(split + '-cases.csv')
            result = cfg['results'][split]
            self.assertEqual(len(rows), n)
            self.assertEqual(result['reports'], n)
            self.assertEqual(result['failed'], sum(r['status'] == 'failed' for r in rows))
            self.assertEqual(result['top1_hits'], sum(int(r['E5_20261203_Top1']) for r in rows))
            for key, expected in result['metrics'].items():
                self.assertAlmostEqual(mean(float(r['E5_20261203_'+key]) for r in rows), expected, places=14)

    def test_changed_definition_cannot_run(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'current.json'
            path.write_text(json.dumps(dict(abc.read(abc.CURRENT), definition_sha256='0'*64)))
            with patch.object(abc, 'CURRENT', path), self.assertRaises(ValueError):
                abc.registration()

    def test_replay_matches_historical_retrieval_and_new_c(self):
        cfg = abc.registration()
        result = abc.read(ROOT / 'docs/frozen-abc/replay.json')
        self.assertEqual(result['manifest_sha256'], cfg['manifest_sha256'])
        self.assertEqual((result['id'], result['arm'], result['seed']), (cfg['id'], 'E5', 20261203))
        with (ROOT / 'docs/ab-test/scores.csv').open() as stream:
            reference = {row['method']: row for row in csv.DictReader(stream)}
        self.assertEqual([r['split'] for r in result['results']], ['validation', 'test'])
        for r in result['results']:
            expected = cfg['results'][r['split']]
            self.assertEqual((r['reports'], r['failed']), (expected['reports'], expected['failed']))
            self.assertEqual(r['metrics']['ABC'], expected['metrics'])
            if r['split'] == 'test':
                for stage in ('A', 'B', 'AB'):
                    for metric, value in r['metrics'][stage].items():
                        self.assertAlmostEqual(value, float(reference[stage][metric]), places=14)


if __name__ == '__main__':
    unittest.main()
