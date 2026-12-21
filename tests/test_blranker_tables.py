"""Integration test of the four table builders on tiny, temporary, synthetic inputs."""
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hyrer.evaluation.protocol import FIELDS
from hyrer.single.analysis import validate_outputs
from hyrer.single.common import SIZES
from hyrer.single.cohort import Cohort
from hyrer.single.comparisons import rq1
from hyrer.single.components import rq2, rq3
from hyrer.single.paired import FAMILIES
from hyrer.single.public import check_comparisons, check_costs
from hyrer.single.replay import scored, models, MAIN, FIXED, ARMS
from hyrer.single.resources import rq4
from hyrer.single.retrieve import identity
from hyrer.single.tables import Book


def fixture(split, root):
    swe = split == 'test'
    n = 13 if swe else 16
    repos = (['django/django']*2 + [f'p{i}' for i in range(11)]) if swe else [f'j{i}' for i in range(n)]
    refs = [dict(dataset_row=i, position=i+1, repository=repo, issue_id=i, before_fix_sha='old',
                 query_sha256='query', labels_sha256='labels', snapshot_sha256='source', gold=['a'],
                 files={'a':'a','b':'b'}) for i,repo in enumerate(repos)]
    history_names = ['old-A_filtered','old-AB','old-A_filtered+C','old-AB+C'] if swe else ['old-AB','old-E5']
    zeros = dict(ap=[0.]*n, summary=dict.fromkeys(FIELDS,0.), failed_by_seed='0', seed='',
                 failed=['0']*n, additional_calls=0)
    old = {k:zeros for k in history_names}
    external = {}
    for m in FAMILIES['rq1_original' if swe else 'rq4_external']:
        calls = 1 if m in FAMILIES['rq4_recovered_additional'] else 0
        external[m] = dict(original=zeros, recovered=dict(zeros,additional_calls=calls),
                           filtered=dict(zeros,changed='0',removed='0'))
    modes = ('S3','S0','S1') if swe else ('S3',)
    replayed = {}
    for mode in modes:
        methods = {'A','Full'}
        if mode == 'S3':
            methods.update(('top3_mean','normalized_logsumexp'))
            if swe:
                methods.update([*FIXED,'Single','0.6B','4B','8B',*set(ARMS)-{MAIN}])
        rows = []
        for i,ref in enumerate(refs):
            order = ['a','b'] if i % 2 else ['b','a']
            cases = {m:scored(order if m in ('A', 'M') else ['a','b'], ['a']) for m in methods}
            times = {k:dict(query=.01,retrieval=.01,max=.05,joint=.02,fusion=.01,total=.1,scoring=.07,
                            allocated=1000,reserved=2000,other=0.) for k in models(mode,split)}
            if 'A' in times:
                times['A'].update(max=0.,joint=0.,fusion=0.,total=.02,scoring=0.)
            rows.append(dict(identity=identity(ref), position=i+1, labels_sha256='labels',
                             cases=cases,times=times,chunk_ids=['x','y'],input_sha256='id'))
        replayed[mode] = rows
    with patch.dict(SIZES, {split:n}), patch('hyrer.single.cohort.references',return_value=external), \
            patch('hyrer.single.cohort.old_routes',return_value=old):
        result = Cohort(split, refs, replayed)
    result.bank.root = root/'stat-cache'
    result.bank.options = dict(seed=3, repetitions=40)
    return result


class PaperTests(unittest.TestCase):
    def test_synthetic_report_tables(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp)
            for name in ('comparisons','components','resources'):
                stack.enter_context(patch(f'hyrer.single.{name}.Book',partial(Book,root=root)))
            stack.enter_context(patch('hyrer.single.components.supervision_rows',
                                      return_value=[dict(label='example',value=1)]))
            stack.enter_context(patch('hyrer.single.resources.offline'))
            stack.enter_context(patch('hyrer.single.resources.OPTIONS',dict(seed=3,repetitions=40)))
            stack.enter_context(patch('hyrer.single.resources.read_json',return_value=dict(
                hardware=dict(info='demo'), peak_allocated=1000, peak_reserved=2000, success=13,
                failed=0, resident_bytes=900, preparation_seconds=1)))
            swe = fixture('test',root)
            java = fixture('ghrb',root)
            books = (rq1(swe), rq2(swe), rq3(swe), rq4(swe,java))
            for book in books:
                validate_outputs(book)
            self.assertEqual(len(books[3].tables['paired-projects']),39)
            self.assertEqual(len(books[3].tables['paired-recovered']),3)
            self.assertEqual(len(books[2].tables['paired-components']),13)
            self.assertEqual(len(books[2].tables['paired-objectives']),9)
            self.assertTrue(all(r['n']==13 for r in books[2].tables['paired-objectives']))
            self.assertEqual(len(books[3].tables['capacity']),5)
            self.assertEqual(len(list(swe.rows())), 13*21)
            self.assertEqual(books[1].tables['decomposition'][0]['entry_pp'],0.)
            self.assertTrue(books[1].tables['decomposition'][0]['rerank_pp'] > 0)
            gold = {d.split:{r['position']:r['gold'] for r in d.refs} for d in (swe,java)}
            cohorts = {d.split:{name:{p:[v] for p,v in zip(gold[d.split],scores,strict=True)}
                                for name,scores in d.ap.items()} for d in (swe,java)}
            with patch('hyrer.single.public.OUT',root):
                check_comparisons(cohorts,gold)
                check_costs(gold['test'])
                path = root/'rq4/timings.csv'
                path.write_text(path.read_text().replace('1000,2000','1800,2000',1))
                with self.assertRaises(ValueError):
                    check_costs(gold['test'])
                # Changing only project membership must fail the project-level check.
                path = root/'rq1/external-cases.csv'
                path.write_text(path.read_text().replace('django/django','p0',1))
                with self.assertRaises(ValueError):
                    check_comparisons(cohorts,gold)
