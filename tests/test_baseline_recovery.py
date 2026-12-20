"""Recovery stages must fail closed, keep input identity and preserve valid output."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / folder) for folder in ('src', 'scripts/analysis', 'scripts/experiments')]

import audit_locagent_full
import recover_baselines
import verify_baseline_recovery as verify
from bug_localization.recovery import agentless, audit, locagent, rrl, trees
from bug_localization.recovery.common import read, sealed, sha256_file, write
from bug_localization.recovery.inference import CONTEXT, Client, ModelFailure
from bug_localization.recovery.vectors import FullQueryEmbedding

FENCE = chr(96) * 3


class RecoveryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.call = self.folder / 'call.json'

    def test_prompt_budget_transport_and_truncation(self):
        client = Client(1, 'agentless')
        client.count = Mock(return_value=CONTEXT)
        client.post = Mock(side_effect=ConnectionError)
        with self.assertRaises(ModelFailure):
            client.generate(self.call, [], 512)
        client.post.assert_not_called()
        client.count.return_value = 100
        with self.assertRaises(ConnectionError):
            client.generate(self.call, [], 512)
        self.assertFalse(self.call.exists())
        client.post.side_effect = None
        client.post.return_value = dict(usage=dict(prompt_tokens=100), choices=[
            dict(finish_reason='length', message=dict(content='partial'))])
        with self.assertRaises(ModelFailure):
            client.generate(self.call, [], 512)
        client.post.reset_mock()
        with self.assertRaises(ModelFailure):
            client.generate(self.call, [], 512)
        client.post.assert_not_called()
        with self.assertRaises(ValueError):
            client.generate(self.call, [], 500)
        receipt = read(self.call)
        receipt['response']['choices'][0]['finish_reason'] = 'stop'
        write(self.call, receipt)
        with self.assertRaises(ValueError):
            client.generate(self.call, [], 512)

    def test_resume_and_prediction_evidence(self):
        sealed(self.call, dict(position=2))
        with self.assertRaises(ValueError):
            sealed(self.call, dict(position=3))
        report = dict(position=2)
        pred = dict(report=report, status='ok', evidence={'call.json': sha256_file(self.call)})
        write(self.folder / 'prediction.json', pred)
        recover_baselines.verify_case(self.folder, report, pred)
        self.assertEqual(verify.verify_prediction(self.folder, report), pred)
        with self.assertRaises(ValueError):
            verify.verify_prediction(self.folder, {})
        write(self.folder / 'extra.json', {})
        with self.assertRaises(ValueError):
            verify.verify_prediction(self.folder, report)
        write(self.call, dict(position=3))
        with self.assertRaises(ValueError):
            recover_baselines.verify_case(self.folder, report, pred)

    def test_resume_does_not_resample_a_completed_stage(self):
        row = dict(position=4)
        case = self.folder / 'cases/0004'
        rows = [(row, {'status': 'failed'})]
        with self.assertRaisesRegex(ValueError, 'Missing generation'):
            list(recover_baselines.pending(self.folder, rows, 'retrieve'))
        write(case / 'files.json', {'choice': 'a.py'})
        route = dict(status='ok', report=row, evidence=recover_baselines.evidence(case))
        write(case / 'routes.json', route)
        self.assertFalse(list(recover_baselines.pending(self.folder, rows, 'generate')))
        self.assertEqual(list(recover_baselines.pending(self.folder, rows, 'retrieve'))[0][-1], case)
        write(case / 'prediction.json', dict(status='ok', report=row, ranking=['a.py'],
                                             evidence=recover_baselines.evidence(case)))
        self.assertFalse(list(recover_baselines.pending(self.folder, rows, 'all')))
        write(case / 'files.json', {'choice': 'b.py'})
        with self.assertRaisesRegex(ValueError, 'Resume mismatch'):
            list(recover_baselines.pending(self.folder, rows, 'all'))

    def test_empty_duplicate_overlength_and_unsafe_rankings(self):
        for files in ([], ['a.py', 'a.py'], ['../secret'], ['/root/x'], list('abcdeF')):
            with self.subTest(files=files), self.assertRaises(ValueError):
                verify.validate_ranking(files, 'cosil', 'ok', recovered=True)
        with self.assertRaises(ValueError):
            verify.validate_ranking(['a'], 'rrl', 'failed', recovered=True)
        verify.validate_ranking([], 'agentless', 'ok', recovered=False)
        verify.validate_ranking([], 'rrl', 'failed', recovered=True)

    def test_locagent_keeps_the_report_and_each_history_separate(self):
        history = [dict(role='system', content='system'), dict(role='user', content='report' * 200),
                   dict(role='assistant', content='search'), dict(role='user',
                   content='a' * 3000 + '\nFile: p/a.py\n' + 'b' * 3000)]
        compacted = locagent.final_messages(history, 300)
        self.assertEqual(compacted[:2], history[:2])
        self.assertIn('File: p/a.py', compacted[-2]['content'])
        client = Mock()
        client.count.return_value = 30
        end = '\n' + FENCE + '\n<function=finish>\n</function>'
        client.generate.side_effect = [FENCE + '\np/fake.py' + end, FENCE + '\np/a.py' + end]
        args = history, ['p/a.py'], self.folder, 1, 5, client, audit_locagent_full.parse_files
        self.assertEqual(locagent.finalize(*args), ['p/a.py'])
        self.assertEqual(client.generate.call_count, 2)
        second = client.generate.call_args_list[1]
        self.assertIn('p/a.py', second.kwargs['grammar'])
        self.assertNotIn('p/fake.py', second.kwargs['grammar'])
        self.assertEqual(second.kwargs['seed'], 1147)
        client.generate.side_effect = ['p/a.py', 'p/a.py']
        with self.assertRaises(ModelFailure):
            locagent.finalize(*args)

    def test_pages_cover_all_paths_and_merge_only_nominations(self):
        files = [f'p/sub/{n}.java' for n in range(8)]
        client = Mock()
        client.count.side_effect = lambda page: 13000 * len(page)
        client.generate.side_effect = lambda path, page, budget, **kw: page[-1]
        selected, raw, pool, sizes = trees.select_files(
            files, list, lambda x: [x], client, self.folder)
        self.assertEqual(sizes, [2] * 4)
        self.assertEqual(selected, [files[-1]])
        self.assertEqual(pool, files[1::2])
        seen = [call.args[1] for call in client.generate.call_args_list]
        self.assertEqual(sum(seen[:-1], []), files)
        self.assertEqual(seen[-1], pool)
        client.generate.side_effect = lambda *args, **kw: 'outside.java'
        with self.assertRaises(ValueError):
            trees.select_files(files, list, lambda x: [x], client, self.folder)
        with self.assertRaises(ModelFailure):
            trees.select_files(files, list, lambda x: [x], client, self.folder, max_pages=2)
        with self.assertRaises(ModelFailure):
            trees.pages(files[:1], list, lambda _: CONTEXT, reserve=1)

    def test_folder_grammar_excludes_shared_root(self):
        files = ['src/main/a/A.java', 'src/main/b/B.java']
        dirs = agentless.filterable_directories(files)
        self.assertEqual(dirs, ['src/main/a/', 'src/main/b/'])
        self.assertEqual(trees.render(dirs, folders=True), 'src/main/  a/ b/')
        self.assertIn('{0,16}', trees.fenced_grammar(dirs, directories=True))
        self.assertEqual(agentless.predict_directories(['a.py'], 'query', None, None, None),
                         (FENCE + '\n' + FENCE, []))

    def test_reuse_only_authenticated_complete_agentless_calls(self):
        messages = [dict(role='user', content='original report')]
        request = dict(stage='files', messages=messages)
        reply = dict(choices=[dict(finish_reason='stop', message=dict(content='p/a.py'))])
        record = dict(status='ok', request=request, payload=dict(messages=messages),
                      request_sha256=agentless.model_digest(request), server_response=reply,
                      response_sha256=agentless.model_digest(reply), response='p/a.py')
        write(self.call, record)
        self.assertEqual(agentless.saved_reply(self.call, 'files', 'report'), 'p/a.py')
        with self.assertRaises(ValueError):
            agentless.saved_reply(self.call, 'irrelevant', 'report')
        with self.assertRaises(ValueError):
            agentless.saved_reply(self.call, 'files', 'unrelated')
        reply['choices'][0]['finish_reason'] = 'length'
        record['response_sha256'] = agentless.model_digest(reply)
        write(self.call, record)
        with self.assertRaises(ValueError):
            agentless.saved_reply(self.call, 'files', 'report')
        write(self.call, dict(record, status='failed', error='Generation truncated or output budget exhausted'))
        self.assertIsNone(agentless.saved_reply(self.call, 'files', 'report'))

    def test_overlength_query_uses_separate_cache_without_slicing(self):
        model = Mock(max_tokens=8192, project=self.folder, config=dict(max_tokens=8192))
        model.tokenizer.return_value = {'input_ids': [1] * 8500}
        text = 'whole body'
        with patch('bug_localization.recovery.vectors.AgentlessEmbedding') as cls:
            FullQueryEmbedding.query(model, text)
            cls.assert_called_once_with(self.folder, dict(max_tokens=32768))
            cls.return_value.__enter__.return_value.query.assert_called_once_with(text)
            self.assertFalse(model.tokenizer.call_args.kwargs['truncation'])
        self.assertEqual(model.config['max_tokens'], 8192)

    def test_vector_replay_checks_identity_full_query_and_actual_chunk_order(self):
        import numpy as np
        from bug_localization.agentless_embedding import format_query, rank_chunks, text_sha256
        identity = dict(query_instruction='Locate', max_tokens=8192)
        doc_id = agentless.model_digest(identity)
        query_id = agentless.model_digest(dict(identity, max_tokens=32768))
        nodes = [dict(text=name, file_path=name, chunk_id=str(i)) for i, name in enumerate(('a.py', 'b.py'))]
        text = format_query('issue', 'Locate')
        info = dict(original_tokens=1, used_tokens=1, max_tokens=8192, truncated=False, over_budget=False)
        query = dict(info, embedding_text=text, text_sha256=text_sha256(text), embedding_identity=query_id,
                     original_tokens=8300, used_tokens=8300, max_tokens=32768)
        record = dict(embedding_identity=doc_id, retrieval_chunk_limit=100, query=query,
                      cache_dir=str(self.folder / 'vectors' / doc_id),
                      documents=[dict(info, text_sha256=text_sha256(n['text'])) for n in nodes],
                      ranked_chunks=rank_chunks(nodes, [0., 1.])[1])
        args = self.folder, nodes, record, identity, 'issue'
        with patch('bug_localization.agentless_embedding.read_cached_vectors') as vectors:
            vectors.side_effect = [np.eye(2), np.array([[0., 1.]])] * 2
            self.assertEqual(audit.vector_ranking(*args), ['b.py', 'a.py'])
            self.assertEqual(vectors.call_args_list[0].kwargs['expected_identity'], doc_id)
            self.assertEqual(vectors.call_args_list[1].kwargs['expected_identity'], query_id)
            record['ranked_chunks'].reverse()
            with self.assertRaises(ValueError):
                audit.vector_ranking(*args)
            query['truncated'] = True
            with self.assertRaisesRegex(ValueError, 'budget'):
                audit.vector_ranking(*args)

    def test_rrl_turn_order_bound_and_review(self):
        author = SimpleNamespace(ANSWER_REVIEW_SYSTEM_PROMPT='review')
        client = Mock()
        chat = rrl.StructuredChat(client, self.folder, ['p/x.py'], author)
        message = [dict(role='system', content='ask'), dict(role='user', content='original query')]
        client.generate.return_value = '{}'
        for _ in range(3):
            chat(message)
        grammars = [call.kwargs['grammar'] for call in client.generate.call_args_list]
        self.assertIn('identifiers', grammars[0])
        self.assertIn('extract_relevant', grammars[1])
        self.assertIn('get_bm25_top30', grammars[2])
        self.assertEqual(message[1]['content'], 'original query')
        client.generate.return_value = json.dumps(dict(function_call='view_readme', args={}))
        for _ in range(5):
            chat(message)
        client.generate.return_value = json.dumps(dict(ranked_files=['p/x.py']))
        chat(message)
        self.assertNotIn('view_readme', client.generate.call_args.kwargs['grammar'])
        chat([dict(role='system', content='review')])
        self.assertIn('view_readme', client.generate.call_args.kwargs['grammar'])
        self.assertTrue(chat.reviewed)
        chat.calls = 24
        with self.assertRaises(rrl.rrl.BudgetExceeded):
            chat(message)

    def test_rrl_infrastructure_error_is_not_a_zero_score(self):
        chat = rrl.StructuredChat(Mock(), self.folder, ['p/x.py'], SimpleNamespace(ANSWER_REVIEW_SYSTEM_PROMPT='review'))
        chat.client.generate.side_effect = ConnectionError('offline')
        with self.assertRaises(rrl.rrl_ghrb.InfrastructureError):
            chat([dict(role='user', content='body')])

    @unittest.skipUnless((ROOT / '.runtime/external-baselines/igsil/CoSIL').exists(),
                         'Requires pinned CoSIL author checkout')
    def test_cosil_author_reflects_on_imports_before_final_ranking(self):
        from bug_localization.recovery import cosil
        for path, issue in (('p/a.py', 1), ('src/A.java', 'id')):
            with self.subTest(path=path):
                client = Mock(model='coder')
                client.count.return_value = 300
                client.generate.return_value = FENCE + '\n' + path + '\n' + FENCE
                inputs = ('report', [path], lambda p, i: ['dependency'])
                with patch.object(cosil, 'inputs', return_value=inputs):
                    pred = cosil.recover(dict(position=1, issue_id=issue), {}, None, self.folder, client)
                self.assertEqual(pred['ranking'], [path])
                self.assertEqual(client.generate.call_count, 2)
                last = client.generate.call_args.args[1][-1]['content']
                self.assertIn("file: " + path + "\n ['dependency']", last)
                self.assertNotIn(cosil.MARKER, last)


class PortableReportTest(unittest.TestCase):
    def setUp(self):
        import report_baseline_recovery
        self.report = report_baseline_recovery
        self.job = 'swe-rrl'
        self.reference = {'RRL': {key: 0.5 for key in verify.FIELDS}}
        self.rows = [dict(position=str(i), dataset_row=str(i - 1), repository='a/b', issue_id=str(i),
                          RRL_failed=str(int(i == 2)), RRL_AP=str(int(i == 1))) for i in (1, 2)]
        self.change = dict(position=2, dataset_row=1, repository='a/b', issue_id=2,
                           previous='failed', status='ok', job=self.job, ranking=['x', 'a'],
                           hit_ranks=[2], gold_count=2, calls=8, prompt_tokens=80, completion_tokens=40,
                           metrics=verify.score_ranking('ok', ['x', 'a'], ['a', 'b']))

    def test_replay_preserves_successes_and_uses_all_labels(self):
        old = self.rows[0].copy()
        summary = self.report.apply(self.job, self.rows, self.reference, [self.change])
        self.assertEqual((summary['n'], summary['recovered'], summary['failed_after']), (2, 1, 0))
        self.assertEqual(summary['after_MAP@10'], 0.625)
        self.assertEqual(summary['new_Top10'], 1)
        self.assertEqual(self.rows[0], old)
        self.assertEqual(self.rows[1]['RRL_AP'], '0.25')

    def test_refuses_extra_missing_mispaired_and_misscored_rows(self):
        for changes in [[], [self.change] * 2, [dict(self.change, issue_id=1)],
                        [dict(self.change, previous='ok')], [dict(self.change, hit_ranks=[1])],
                        [dict(self.change, gold_count=1)], [dict(self.change, hit_ranks=[2, 2])]]:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.report.apply(self.job, self.rows, self.reference, changes)

    def test_unsolved_case_is_still_in_denominator(self):
        failed = dict(self.change, status='failed', ranking=[], hit_ranks=[],
                      metrics=verify.score_ranking('failed', [], ['a', 'b']))
        summary = self.report.apply(self.job, self.rows, self.reference, [failed])
        self.assertEqual((summary['failed_after'], summary['after_MAP@10']), (1, 0.5))

    def test_expected_recovery_sets_are_in_the_published_tables(self):
        expected = {'swe': {'LocAgent': 448, 'Agentless': 76, 'RRL': 101, 'CoSIL': 1},
                    'ghrb': {'RRL': 11, 'Agentless': 51, 'CoSIL': 43}}
        for group, counts in expected.items():
            rows, _, _ = self.report.original(group)
            self.assertEqual({name: sum(int(r[name + '_failed']) for r in rows) for name in counts}, counts)

    def test_exported_rankings_only_replace_the_prior_failures(self):
        out = self.report.OUT
        changes = [json.loads(line) for line in (out / 'corrections.jsonl').read_text().splitlines()]
        main = [r for r in changes if r['job'] not in ('swe-cosil', 'ghrb-rrl')]
        self.assertEqual(len(changes), 731)
        self.assertEqual(len(main), 719)
        self.assertEqual(len({(r['job'].split('-')[0], r['position']) for r in main}), 603)
        self.assertEqual(sum(r['metrics']['Top10'] for r in main), 582)
        for dataset in ('swe', 'ghrb'):
            rows, prior, _ = self.report.original(dataset)
            for job in self.report.RUNS:
                if job.startswith(dataset + '-'):
                    selected = [r for r in changes if r['job'] == job]
                    result = self.report.apply(job, rows, prior, selected)
                    self.assertEqual(result['failed_after'], 0)
            self.assertEqual(rows, self.report.csv_rows(out / (dataset + '-cases.csv')))


if __name__ == '__main__':
    unittest.main()
