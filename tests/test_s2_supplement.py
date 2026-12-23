"""CPU regressions for the additional retrieval mode and the extended statistical family."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from hyrer.retrieval.chunking import span_id
from hyrer.reranking.evidence import file_packets, rerank_document_text
from hyrer.single.chunks import render
from hyrer.single.cohort import Cohort
from hyrer.single.common import EXP, SIZES
from hyrer.single.infer import MAIN, allowed
from hyrer.single.paired import TestBank
from hyrer.single.public import csv_rows, scores
from hyrer.single.replay import scored, models
from hyrer.single.retrieve import identity
from hyrer.single.s2_prefix import validate
from hyrer.single.s2_results import adjacent, extend_family, paired_cases, rankings
from hyrer.single.s2_verify import methods, PLAN


class SupplementTests(unittest.TestCase):
    def test_adjacent_rows_compare_to_the_immediately_previous_mode(self):
        modes = ('S0','S1','S2','S3')
        summary = [dict(method=name,n=3,**{k:0.5 for k in ('MAP@10','Top1','Top50','Recall@50','Recall@10')})
                   for mode in modes for name in methods(mode)]
        stats = [dict(left=a,right=b,delta_pp=i,p_holm=0.8)
                 for i in range(1,4) for a,b in zip(methods(modes[i]),methods(modes[i-1]),strict=True)]
        table = list(adjacent(summary,stats))
        self.assertEqual([r['reference'] for r in table],[None,'S0','S1','S2'])
        for kind in ('A','Full'):
            self.assertEqual([r[kind+'_delta_pp'] for r in table],[None,1,2,3])

    def test_s2_is_test_only(self):
        self.assertNotIn('S2', EXP['prefix_modes'])
        self.assertEqual(models('S2','test'), (MAIN,))
        self.assertTrue(allowed('S2','test',MAIN))
        for split in ('train','ghrb','validation'):
            self.assertFalse(allowed('S2',split,MAIN))
            with self.assertRaises(ValueError):
                models('S2',split)
        for model in ('E5-20261204','E1-20261203','0.6B','4B','8B'):
            self.assertFalse(allowed('S2','test',model))

    def test_clipped_fields_are_never_expanded_or_removed_from_reranking(self):
        fields = {'path':'long/n','class':'<module>','signature':'def f('}
        raw = dict(file_path='long/name.py', route='blagent_ast', parent_id=0, start_byte=10,
                   end_byte=12, chunk_id=span_id('blagent_ast','long/name.py',0,10,12),
                   structure=dict(clipped_fields=fields), code='  ', s3_token_count=40)
        s3 = 'Path: long/n\nClass: <module>\nSignature: def f(\n\n  '
        for mode,text in [('S0','<empty>'),('S1','Path: long/n\n\n  '),
                          ('S2','Path: long/n\nClass: <module>\n\n  '),('S3',s3)]:
            doc = render(raw,mode)
            validate(doc,mode)
            self.assertEqual(doc['index_text'],text)
            self.assertEqual(rerank_document_text(doc),s3)
            self.assertIn(s3,file_packets([doc])[0]['document'])
            for field in ('index_text','rerank_text','chunk_id'):
                with self.assertRaises(ValueError):
                    validate(dict(doc,**{field:'bad'}),mode)

    def test_original_labels_and_s2_permutation(self):
        ref = dict(dataset_row=7,position=8,repository='r',issue_id=1,before_fix_sha='sha',
                   query_sha256='query',labels_sha256='labels',snapshot_sha256='source')
        paths, labels = ['foo','bar'], ['bar','excluded']
        case = dict(identity=identity(ref),position=8,labels_sha256='labels',input_sha256='id',
                    cases={'A':scored(paths,labels),'Full':scored(paths[::-1],labels)})
        with patch.dict(SIZES,test=1):
            data = Cohort('test',[ref],{'S2':[case]},objectives=False,include_external=False)
        self.assertEqual([r['method'] for r in data.rows()], list(methods('S2')))
        item, = rankings(data)
        self.assertEqual(item['Full'],[2,1])
        past = [dict(position=8,method=name,first_rank='',**{'MAP@10':'0.0'})
                for mode in ('S0','S1','S3') for name in methods(mode)]
        with patch('hyrer.single.s2_results.csv_rows',return_value=past):
            comparison, = paired_cases(data)
            self.assertEqual(comparison['S2_A_rank'],2)
            self.assertEqual(comparison['S2_Full_rank'],1)
            self.assertEqual(comparison['S3_A_rank'],'')
            self.assertEqual(comparison['S2_A_AP@10'],.25)
        self.assertEqual(scores(item['Full'],item['A'],set(labels))[1]['MAP@10'],.5)
        self.assertEqual(data.summary('S2-A')['MAP@10'],.25)
        with self.assertRaises(ValueError):
            scores([2,2],paths,set(labels))

    def test_only_four_new_raw_tests(self):
        pairs = PLAN['analysis']['add']
        values = {m:{'MAP@10':[i/10,0.,1.]} for i,m in enumerate(sorted({m for p in pairs for m in p}))}
        with TemporaryDirectory() as tmp:
            bank = TestBank(['x','x','y'],Path(tmp),dict(seed=1,repetitions=50))
            with patch.object(bank,'compare',wraps=bank.compare) as call:
                result = extend_family(bank,values)
                self.assertEqual(call.call_count,4)
            self.assertEqual(len(result),17)
            self.assertEqual([[r['left'],r['right']] for r in result[-4:]],pairs)
            self.assertTrue(all(r['tests']==17 and r['p_holm']>=r['p_raw'] for r in result))
            old = csv_rows('rq3/paired-components.csv')
            for r,record in zip(result[:13],old,strict=True):
                for k in ('test_id','p_raw','low_pp','high_pp','delta_pp'):
                    self.assertEqual(str(r[k]),record[k])
