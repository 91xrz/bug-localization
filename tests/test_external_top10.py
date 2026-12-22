"""Depth controls for the file localization experiments must not alter the old protocols."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / directory) for directory in ('scripts/analysis', 'scripts/experiments', 'src')]
from bug_localization import external_top10 as top
from bug_localization.complete_top10 import continue_list
from bug_localization.agentless_core import combine_rankings
from bug_localization.bm25 import ranking_metrics
from bug_localization.recovery.inference import ModelFailure
from collect_external_top10 import observed_files
from report_external_top10 import (VIEWS, VOTES, append_paths, check_inputs, holm, matched_depth, score, variants,
                                   predictions, table)
from bug_localization.recovery.common import sha256_file, write
import run_external_top10 as runner


def response(paths):
    return '\n'.join([chr(96) * 3, *paths, chr(96) * 3])


class DepthTest(unittest.TestCase):
    def setUp(self):
        self.files = [f'src/f{i}.py' for i in range(20)]

    def test_vote_recounts_shared_paths_and_caps_the_result(self):
        model = self.files[:5]
        retrieved = self.files[5:14] + [model[-1], model[0]]
        self.assertEqual(combine_rankings(model, retrieved), model[:3] + retrieved[:3])
        self.assertEqual(top.agentless_vote(model, retrieved), [model[-1]] + model[:4] + retrieved[:5])
        self.assertEqual(top.agentless_vote([], retrieved), retrieved[:10])
        self.assertEqual(top.agentless_vote([model[0]] * 12, []), [model[0]])
        self.assertEqual(top.agentless_vote([], []), [])

    def test_prefix_extends_without_duplicates_or_fabricated_results(self):
        self.assertEqual(append_paths(self.files[:3], self.files[::-1]), self.files[:3]+self.files[:-8:-1])
        self.assertEqual(append_paths(self.files[:2], self.files[:4]), self.files[:4])
        self.assertEqual(append_paths(self.files, self.files), self.files[:10])
        self.assertEqual(append_paths([], self.files), [])
        self.assertIsNone(append_paths(None, self.files))

    def test_metrics_include_all_labels_and_respect_each_cutoff(self):
        order = self.files[:10]
        gold = [order[i] for i in [1, 4, 5, 9]] + self.files[10:]
        metrics = score(10, [2, 5, 6, 10], len(gold))
        for k in (3, 5, 10):
            expected = ranking_metrics(order, gold, k)
            self.assertEqual(metrics[f'MAP@{k}'], expected['average_precision_at_k'])
            self.assertEqual(metrics[f'MRR@{k}'], expected['reciprocal_rank_at_k'])
            self.assertEqual(metrics[f'Recall@{k}'], expected['recall_at_k'])
        self.assertEqual(score(10, [10], 1)['Top5'], 0)
        self.assertEqual(score(10, [10], 1)['Top10'], 1)
        self.assertEqual(score(-1, [], 2)['failed'], 1)
        self.assertEqual(score(0, [], 2)['empty'], 1)
        for invalid in [(-1, [1], 1), (10, [7, 7], 2), (4, [5], 2), (2, [1, 2], 1), (1, [], 0)]:
            with self.assertRaises(ValueError):
                score(*invalid)

    def test_seed_and_dataset_coverage(self):
        self.assertEqual([s for n, s, key in variants('swe') if n == 'GenLoc'], ['42', '43'])
        self.assertEqual([s for n, s, key in variants('ghrb') if n == 'GenLoc'], ['42'])
        self.assertEqual([s for n, s, _ in variants('ghrb') if n == 'LocAgent'], ['42'])

    def test_both_lists_are_cut_at_the_same_per_report_depth(self):
        records = []
        for pos, length in enumerate([3, 10, 0, -1], 1):
            for method in ('E5', 'BLRanker', 'CoSIL'):
                base = method != 'CoSIL'
                item = dict(dataset='swe', position=pos, method=method,
                            seed='20261203' if base else '42', gold_count=1)
                for view in ('original', 'recovered', 'expanded', 'distinct10', 'native10'):
                    item[view + '_len'] = 10 if base else length
                    item[view + '_hits'] = '4' if base else ''
                records.append(item)
        matches = matched_depth(table(records))
        self.assertEqual(len(matches), 10)
        for row in matches:
            self.assertEqual(row['n'], 2)
            self.assertEqual(row['mean_depth'], 6.5)
            self.assertEqual(row['baseline_MAP'], .125)
            self.assertEqual(row['baseline_MAP_excluded'], .125)

    def test_holm_adjustments_are_monotone_and_capped(self):
        result = holm([{'p': p} for p in [.02, .015, .8, .6]])
        self.assertEqual([row['p_holm'] for row in result], [.06, .06, 1., 1.])

    def test_portable_verification_rejects_changed_order_and_mixed_sources(self):
        ref = dict(position='1', dataset_row='0', repository='repo', issue_id='9')
        rows, predictions = [], []
        for name, seed, _ in variants('swe'):
            item = dict(dataset='swe', **ref, method=name, seed=seed, gold_count='1')
            fresh = name in ('CoSIL', 'Agentless')
            for view in VIEWS + VOTES:
                short = view in ('original', 'recovered', 'expanded') or (view == 'distinct10' and not fresh)
                item[view + '_len'] = '4' if short else '10'
                item[view + '_hits'] = '' if short else '6'
            rows.append(item)
            if fresh:
                predictions.append(dict(dataset='swe', position=1, method=name, status='ok', page_sizes=[20],
                                        ranking=self.files[:4], initial=self.files[:4], reflected=self.files[:4],
                                        retrieval=[], prediction_sha256='a'*64, gold_count=1, hits=[],
                                        calls=1 + int(name == 'CoSIL'), prompt_tokens=123, completion_tokens=20,
                                        continued=self.files[:10], continuation_sha256='b'*64, continued_hits=[6],
                                        extra_calls=1, extra_prompt_tokens=140, extra_completion_tokens=30))

        def verify():
            with patch.dict('report_external_top10.NAMES', {'swe': 1}):
                return list(check_inputs('swe', iter(rows), iter(predictions), [ref], [ref]))

        values = verify()
        self.assertEqual(len(values), len(rows))
        self.assertTrue(all(v['native10']['Top10'] == 1 for _, _, _, v in values))
        rows[1]['native10_hits'] = ''
        with self.assertRaisesRegex(ValueError, 'Switched source'):
            verify()
        rows[1]['native10_hits'] = '6'
        predictions[0]['continued'].reverse()
        with self.assertRaisesRegex(ValueError, 'continuation'):
            verify()

    def test_only_legal_observation_paths_with_one_vote_per_call(self):
        calls = [dict(status='ok', observation='src/a.py:main src/a.py tests/test_b.py /fake/q.py'),
                 dict(status='failed', observation='src/b.py'),
                 dict(status='ok', observation='src/c.py src/b.py src/a.py')]
        valid = {'src/a.py', 'src/b.py', 'src/c.py'}
        self.assertEqual(observed_files(calls, valid), [['src/a.py'], ['src/c.py', 'src/b.py', 'src/a.py']])

    def test_fusion_requires_paired_candidate_inventory(self):
        with TemporaryDirectory() as tmp:
            meta = dict(position=12, dataset_row=11, repository='example', issue_id=8,
                        before_fix_sha='commit', query_sha256='query')
            case = dict(method='agentless', report=meta, status='ok', candidates_sha256='files', page_sizes=[20],
                        initial=self.files[:8], calls={'files': 'digest'}, prompt_tokens=55, completion_tokens=22)
            path = Path(tmp) / 'agentless/swe/0012/prediction.json'
            write(path, case)
            old = dict(**meta, retrieval=self.files[6:16], candidates_sha256='files')
            result = predictions(Path(tmp), 'Agentless', 'swe', old, sha256_file(path))
            self.assertEqual(result['ranking'], self.files[6:8] + self.files[:6] + self.files[8:10])
            with self.assertRaises(ValueError):
                predictions(Path(tmp), 'Agentless', 'swe', dict(old, candidates_sha256='changed'), sha256_file(path))
            with self.assertRaises(ValueError):
                predictions(Path(tmp), 'Agentless', 'swe', dict(old, issue_id=9), sha256_file(path))

    def test_grammar_limits_match_real_candidates(self):
        self.assertIn('{10}', top.grammar(self.files))
        self.assertIn('{3}', top.grammar(self.files[:3]))
        self.assertEqual(top.parse(response(self.files[:10]), self.files), self.files[:10])
        self.assertEqual(top.parse(response([self.files[0]] * 10), self.files), self.files[:1])
        with self.assertRaises(ValueError):
            top.parse(response(self.files[:9] + ['absent.py']), self.files)
        with self.assertRaises(ValueError):
            top.parse(response(self.files[:5]), self.files)

    def test_repeated_predictions_cannot_starve_the_continuation(self):
        stages = []

        def ask(label, message, grammar):
            remaining, selected, n = message
            self.assertFalse(set(remaining) & set(selected))
            self.assertIn('{' + str(n) + '}', grammar)
            stages.append(label)
            return response([remaining[0]] * n)

        result = continue_list(self.files[:2], self.files, lambda *args: args, ask, lambda _: 20)
        self.assertEqual(result, self.files[:10])
        self.assertEqual(len(stages), 8)
        self.assertEqual(continue_list(result, self.files, None, None, None), result)
        with self.assertRaises(ValueError):
            continue_list([], self.files, None, None, None)

    def test_continuation_rejects_previously_ranked_paths(self):
        with self.assertRaises(ValueError):
            continue_list(self.files[:9], self.files, lambda *args: args,
                          lambda *args: response(self.files[:1]), lambda _: 20)

    @unittest.skipUnless((ROOT / top.CFG['cosil']['author_prompts']).exists(), 'local CoSIL checkout required')
    def test_cosil_both_stages_with_pinned_templates_and_imports(self):
        for dataset in ['swe', 'ghrb']:
            files = [p.replace('.py', '.java') for p in self.files] if dataset == 'ghrb' else self.files
            issue = 'Fix top-5 and return top 5 files in report.py'
            seen = []

            def ask(stage, messages, grammar):
                seen.append(stage)
                system, content = (m['content'] for m in messages)
                self.assertIn('top-10', system)
                self.assertIn(issue, content)
                self.assertIn('file10.' + files[0].split('.')[-1], content)
                self.assertIn('{10}', grammar)
                if stage == 'reflection':
                    self.assertIn('return top 10 files', content)
                    for p in files[:10]:
                        self.assertIn('import ' + p, content)
                    return response(files[1:10] + files[1:2])
                self.assertIn('finally confirm 10 file names', content)
                return response(files[:10])

            with patch.object(top, 'inputs', return_value=(issue, files, lambda p: ['import '+p], 'sha')):
                got = top.localize('cosil', dataset, {}, ask, lambda m: 10)
            self.assertEqual(seen, ['files', 'reflection'])
            self.assertEqual(got['ranking'], files[1:10] + files[:1])

    @patch.object(top, 'agentless_template', return_value=('Python', '{problem_statement} {structure} at most 5 files'))
    def test_agentless_paging_and_capped_merge(self, template):
        stages = []

        def ask(stage, messages, grammar):
            stages.append(stage)
            self.assertIn('10 distinct files', messages[-1]['content'])
            return response(self.files[10:] if stage == 'page_01' else self.files[:10])

        with patch.object(top, 'inputs', return_value=('issue', self.files, None, 'sha')):
            counts = iter([top.CONTEXT, 50, 50])
            result = top.localize('agentless', 'swe', {}, ask, lambda _: next(counts))
        self.assertEqual(result['initial'], self.files[:10])
        self.assertEqual(stages, ['page_00', 'page_01', 'files'])
        self.assertEqual(result['page_sizes'], [10, 10])

    def test_incomplete_replay_and_infrastructure_errors_are_not_zero_scores(self):
        with TemporaryDirectory() as tmp:
            args = Path(tmp), 'agentless', 'swe', dict(position=2), 0
            with patch.object(top, 'localize', side_effect=ConnectionError):
                with self.assertRaises(ConnectionError):
                    runner.run_case(*args, client=object())
            with patch.object(top, 'localize', side_effect=ModelFailure('budget')):
                with self.assertRaises(ValueError):
                    runner.run_case(*args)
                proof = runner.run_case(*args, client=object())
                self.assertEqual(runner.run_case(*args), proof)
                with self.assertRaises(ValueError):
                    runner.run_case(*args[:3], dict(position=2, issue_id=4), 0)


if __name__ == '__main__':
    unittest.main()
