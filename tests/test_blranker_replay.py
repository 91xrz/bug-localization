"""Synthetic tie, omission and fixed-head tests for the paper's offline checks."""
import unittest

from hyrer.reranking.inference import fuse_scores
from hyrer.single.replay import orders, scored, timing, FIXED


class ReplayTests(unittest.TestCase):
    def fixture(self):
        paths = [f'f{i}.py' for i in range(12)]
        docs = [dict(file_path=name, chunk_id=f'{name}-{i}') for name in paths for i in range(2)]
        inp = dict(paths=paths, documents=docs, prior={p: (11-i)/11 for i, p in enumerate(paths)})
        z = {p: float(i) for i, p in enumerate(paths)}
        z[paths[3]] = z[paths[2]]
        order = sorted(paths, key=lambda p: -z[p])
        u = {p: (50. if p == paths[5] else 0.) for p in order[:10]}
        chunks = [s for name in paths for s in (-z[name], z[name])]
        out = dict(chunks=chunks, order=order, z=z, u=u, ranking=fuse_scores(order, z, u, inp['prior']))
        return inp, out

    def test_first_evidence_ties_and_tail(self):
        inp, out = self.fixture()
        ranks = orders(inp, out)
        self.assertEqual(ranks['Single'], inp['paths'])
        self.assertEqual(ranks['Max'][:3], ['f11.py', 'f10.py', 'f9.py'])
        self.assertEqual(ranks['Max'][8:10], ['f2.py', 'f3.py'])
        self.assertEqual(ranks['M'][:10], inp['paths'][2:12])
        self.assertEqual(ranks['Full'][0], 'f5.py')
        self.assertEqual(ranks['NoPrior'][0], 'f5.py')
        self.assertEqual(ranks['NoJoint'][0], 'f11.py')
        for key in FIXED:
            self.assertEqual(ranks[key][10:], ['f1.py', 'f0.py'])
            self.assertEqual(scored(ranks[key], ['f1.py', 'f2.py'])['metrics']['Recall@10'], .5)
        out['ranking'] = out['order']
        with self.assertRaises(ValueError):
            orders(inp, out)

    def test_duplicate_or_unbound_raw_score(self):
        inp, out = self.fixture()
        inp['documents'][1]['chunk_id'] = inp['documents'][0]['chunk_id']
        with self.assertRaises(ValueError):
            orders(inp, out)
        inp, out = self.fixture()
        out['chunks'][1] = float('nan')
        with self.assertRaises(ValueError):
            orders(inp, out)

    def test_all_gold_and_coverage(self):
        x = scored([str(i) for i in range(50)], ['0', '10', '49', 'missing'])
        self.assertEqual(x['hits'], [1, 11, 50])
        self.assertEqual(x['metrics']['Top50'], 1)
        self.assertEqual(x['metrics']['Recall@50'], .75)
        self.assertEqual(x['metrics']['MAP@10'], .25)
        self.assertEqual(scored(['a'], ['b'])['first_rank'], 0)
        self.assertEqual(scored([], ['b'], 'failed')['metrics']['MAP@10'], 0)
        with self.assertRaises(ValueError):
            scored(['b'], ['b'], 'failed')
        with self.assertRaises(ValueError):
            scored(['a', 'a'], ['a'])

    def test_breakdown(self):
        times = dict(query_seconds=.04, retrieval_seconds=.02, max_seconds=.5, joint_seconds=.4,
                     fusion_seconds=.01, total_seconds=1.)
        item = dict(model='4B', timings=times, prediction=dict(ranking=['x'], scoring_seconds=.91),
                    peak_allocated=1, peak_reserved=2)
        result = timing(item, True)
        self.assertAlmostEqual(result['scoring'], .9)
        self.assertAlmostEqual(result['other'], .03)
        times['total_seconds'] = .5
        with self.assertRaises(ValueError):
            timing(item, True)


class PairedTests(unittest.TestCase):
    def test_holm_order_and_stepdown(self):
        from hyrer.single.paired import holm, objective_contrasts
        rows = [dict(scope='all', left='F', right=str(i), p_raw=p)
                for i,p in enumerate([.02, .01, .011, .9])]
        result = holm(rows, 'synthetic')
        self.assertEqual([r['p_holm'] for r in result], [.04, .04, .04, .9])
        self.assertEqual(len(objective_contrasts()), 9)
        self.assertIn(('E5-mean', 'E3-mean'), objective_contrasts())

    def test_raw_test_reused_and_no_doubling(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hyrer.single.paired import TestBank
        with TemporaryDirectory() as tmp:
            bank = TestBank(['p','p','q'], Path(tmp), options=dict(seed=20261218, repetitions=400))
            data = {'a':[.2,.5,.5], 'b':[.1,.5,.6], 'b2':[.1,.5,.6]}
            row = bank.compare('a','b',data)
            again = bank.compare('a','b2',data)
            self.assertEqual(len(bank.used), 1)
            self.assertEqual(row['n'], 3)
            self.assertEqual(row['test_id'], again['test_id'])
            self.assertEqual([row[k] for k in ('wins','ties','losses')], [1,1,1])
            self.assertAlmostEqual(row['delta_pp'], 0.)
            self.assertTrue(bank.compare('a','a',data)['p_raw'] == 1.)
            self.assertEqual(bank.compare('a','b',data,mask=[True,False,False])['n'], 1)
            with self.assertRaises(ValueError):
                bank.compare('a','b',dict(data,b=[0.,1.]))


class TableTests(unittest.TestCase):
    def test_transitions_and_decomposition(self):
        import numpy as np
        from types import SimpleNamespace
        from hyrer.single.cohort import Cohort
        from hyrer.single.components import decomposition, transitions
        a = ['a', 'b'] + [str(i) for i in range(9)] + ['c']
        mid = ['a', 'b', 'c'] + [str(i) for i in range(9)]
        full = ['c', 'b', 'a'] + [str(i) for i in range(9)]
        cases = {k:[scored(rank, [label]) for label in ('a','b','b','c','d')]
                 for k,rank in [('A',a),('M',mid),('Full',full)]}
        metrics = {k:{m:np.array([r['metrics'][m] for r in cases[k]]) for m in ('MAP@10','Top1')}
                   for k in cases}
        data = SimpleNamespace(cases=cases, metrics=metrics, n=5)
        data.first_changes = lambda l,r:Cohort.first_changes(data,l,r)
        matrix, changes = transitions(data,'A','Full')
        self.assertEqual(len(matrix), 4)
        self.assertEqual(changes['gained'], 1)
        self.assertEqual(changes['lost'], 1)
        self.assertEqual(changes['from_11_to_50'], 1)
        self.assertEqual(matrix[-1]['miss'], 1)
        for row in decomposition(data):
            self.assertAlmostEqual(row['entry_pp']+row['rerank_pp'], row['total_pp'])

    def test_csv_precision_and_readable_markdown(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from hyrer.single.tables import Book, csv_file
        from hyrer.single.external import csv_rows
        with TemporaryDirectory() as tmp:
            book = Book('x', 'Example', 'Demo', Path(tmp))
            book.add('rank','metrics',[{'MAP@10':1/3,'n':1,'method':'A|B'}])
            book.finish()
            text = (book.path/'table.md').read_text()
            self.assertIn('33.33%', text)
            self.assertIn(r'A\|B', text)
            self.assertEqual(float(csv_rows(book.path/'rank.csv')[0]['MAP@10']),1/3)
            with self.assertRaises(ValueError):
                csv_file(book.path/'bad.csv',[dict(v=float('nan'))])


class IntegrityTests(unittest.TestCase):
    def test_aggregation_leaders_check_every_file_before_truncation(self):
        from hyrer.single.audit import orders
        from hyrer.single.diagnostics import aggregation_leaders
        ref = dict(position=1,dataset_row=0,repository='r',issue_id=1,gold=['long.py'])
        scores = {'long.py':[['a',.8],['b',-.5]],'short.py':[['c',.79]]}
        rankings,_ = orders(scores,.1)
        raw = dict(scores=scores,rankings=rankings)
        leaders = list(aggregation_leaders(ref,raw))
        self.assertEqual([r['path'] for r in leaders],['long.py','short.py','short.py'])
        self.assertLess(leaders[-1]['max_abs_error'],1e-12)
        rankings['normalized_logsumexp'][-1][1] += .01
        with self.assertRaises(ValueError):
            list(aggregation_leaders(ref,raw))

    def test_archive_omits_own_log_and_exit(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import patch
        from hyrer.single import archive
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/'artifacts/work'
            logs = root/'artifacts/logs'
            for folder in (work/'replay',work/'analysis',logs,root/'results/blranker'):
                folder.mkdir(parents=True)
            receipt = work/'analysis/complete.json'
            receipt.touch()
            for name in ('archive-analysis.log','archive-analysis.exit','analysis.log'):
                (logs/name).touch()
            with patch.object(archive,'ROOT',root), patch.object(archive,'WORK',work):
                self.assertEqual(archive.source_paths('analysis'),sorted([logs/'analysis.log',receipt]))

    def test_read_only_public_identity_check(self):
        from hyrer.single.public import check_inputs, TOTAL
        gold, scale = check_inputs()
        self.assertEqual({k:len(v) for k,v in gold.items()},TOTAL)
        self.assertGreater(scale,0.)

    def test_archive_checks_payload_and_refuses_replacement(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from hyrer.single.archive import hashes, write_bundle, verify_bundle
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            p = base/'result.txt'
            p.write_text('ok')
            out = base/'sealed.tar'
            entries = hashes([p],base)
            write_bundle(out, entries, base)
            verify_bundle(out, entries)
            with self.assertRaises(ValueError):
                verify_bundle(out, [(p.name,2,'wrong')])
            with self.assertRaises(FileExistsError):
                write_bundle(out, entries, base)
            with self.assertRaises(ValueError):
                verify_bundle(out, entries, restore_root=base/'target')
            source = base/'artifacts/work'
            source.mkdir(parents=True)
            (source/'case.json').write_bytes(b'{}')
            entries = hashes([source/'case.json'],base)
            sealed = base/'cases.tar'
            write_bundle(sealed,entries,base)
            verify_bundle(sealed,entries,restore_root=base/'target')
            self.assertEqual((base/'target/artifacts/work/case.json').read_bytes(),b'{}')
            with self.assertRaises(FileExistsError):
                verify_bundle(sealed,entries,restore_root=base/'target')
