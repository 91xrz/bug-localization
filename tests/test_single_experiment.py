"""CPU tests for the isolated single-route runner; no historical server data required."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

from hyrer.retrieval.chunking import span_id
from hyrer.single.common import CFG, EXP
from hyrer.single.fit import Journal
from hyrer.single.retrieve import assemble
from hyrer.single.supervision import plan
from hyrer.single.chunks import render


class ExperimentTests(unittest.TestCase):
    def test_one_fixed_partition_and_prior(self):
        self.assertNotIn('hypothesis', CFG)
        self.assertEqual(EXP['seeds'], [20261203,20261204])
        self.assertEqual(EXP['main'], 'E5-20261203')
        self.assertEqual(EXP['objectives'], {'E1':'label','E3':'kd','E5':'mixed'})
        files={'a.py':'a','b.py':'b'}
        sample=dict(dataset_row=0,repository='owner/repo',issue_id=1,before_fix_sha='rev',
                    query_sha256='q',snapshot_sha256='s',files=files,report='bug',split='test')
        query=dict(query_sha256='q',embedding_text='Instruct: task\nQuery: bug')
        raw={}
        for path,k in files.items():
            raw[k]=[dict(file_path=path,chunk_id=span_id('blagent_ast',path,0,0,1),route='blagent_ast',
                         parent_id=0,start_byte=0,end_byte=1,code='x',
                         structure={'clipped_fields':dict(path=path,**{'class':'Foo'},signature='bar()')})]
        cat={k:[(raw[k][0]['chunk_id'],1,1,i)] for i,k in enumerate(raw)}
        with patch('hyrer.single.retrieve.documents',side_effect=lambda k,m:[render(raw[k][0],m)]):
            inputs=[]
            for mode in ('S0','S1','S2','S3'):
                scores,inp=assemble(sample,mode,cat,np.eye(2),query,np.array([1.,0.]))
                inputs.append(inp['input'])
                self.assertEqual(inp['input']['prior'],{'a.py':1.,'b.py':0.})
                self.assertEqual(scores['rankings']['top3_mean'],[['a.py',1.],['b.py',0.]])
            for field in ('chunk_id','rerank_text','code'):
                self.assertEqual(len({inp['documents'][0][field] for inp in inputs}),1)
            self.assertEqual(len({inp['documents'][0]['index_text'] for inp in inputs}),4)
            s2=inputs[2]['documents'][0]
            self.assertEqual(s2['index_text'],'Path: a.py\nClass: Foo\n\nx')
            self.assertEqual(s2['rerank_text'],'Path: a.py\nClass: Foo\nSignature: bar()\n\nx')
            empty=assemble(dict(sample,files={}), 'S3',{},None,query,None)[1]['input']
            self.assertTrue(empty['empty_reason'])

    def test_partial_pairs_need_only_base(self):
        row=dict(input=dict(paths=['a','b','c']),gold=['a','absent'],repository='o/p',issue_id=0,
                 dataset_row=2,before_fix_sha='rev')
        scores={'a':0.,'b':2.,'c':1.}
        self.assertEqual(plan(row,scores)['reason'],'partial')
        self.assertEqual(len(plan(row,scores)['pairs']),2)
        self.assertEqual(plan(dict(row,gold=['z']),scores)['reason'],'no_positive')
        self.assertEqual(plan(dict(row,gold=['a','b','c']),scores)['reason'],'no_negative')
        self.assertEqual(plan(row,scores),plan(dict(row,teacher_scores={'a':float('nan')}),scores))

    def test_resume_restores_optimizer_weights_and_rng(self):
        def model():
            p=torch.nn.Parameter(torch.tensor([.5]))
            return {'p':p}, torch.optim.AdamW([p],lr=.025)
        def update(params,opt):
            opt.zero_grad()
            (params['p']**2).sum().backward()
            opt.step()
        with tempfile.TemporaryDirectory() as tmp, patch('hyrer.single.fit.peak',return_value={}):
            dest=Path(tmp)
            journal=Journal(dest)
            journal.bind(dict(accumulate_reports=1),{'model':'local'})
            params,opt=model()
            update(params,opt)
            journal.persist(1,[1.],params,opt)
            rand=torch.rand(3)
            update(params,opt)
            restored=Journal(dest)
            restored.bind(dict(accumulate_reports=1),{'model':'local'})
            p2,o2=model()
            self.assertEqual(restored.restore(p2,o2),(1,[1.]))
            self.assertTrue(torch.equal(rand,torch.rand(3)))
            update(p2,o2)
            self.assertTrue(torch.equal(params['p'],p2['p']))
            with self.assertRaises(ValueError):
                Journal(dest).bind(dict(accumulate_reports=2),{'model':'local'})

    def test_offline_retrieval_audit(self):
        from hyrer.single.audit import orders, verify_evidence
        from hyrer.pipeline import prepare_single_a
        scores={'b.py':[['z',.7],['y',.7],['x',.1],['o',.0]],'a.py':[['a',.7]]}
        ranked,ids=orders(scores,.1)
        self.assertEqual(ranked['max'],[['a.py',.7],['b.py',.7]])
        self.assertEqual(ids['b.py'],['y','z','x'])
        self.assertAlmostEqual(ranked['top3_mean'][1][1],.5)
        self.assertLess(ranked['normalized_logsumexp'][1][1],.7)
        docs=[dict(chunk_id=i,file_path=p,index_text='x',rerank_text='x')
              for p,items in scores.items() for i,_ in items]
        inp=prepare_single_a(dict(status='ok',query='q',scores=scores,documents=docs,
                                  retrieval_backend='local_exact_cosine'))
        verify_evidence(inp,ranked['max'],ids)
        inp['prior']['b.py']=.2
        with self.assertRaises(ValueError):
            verify_evidence(inp,ranked['max'],ids)
        with self.assertRaises(ValueError):
            orders({'tests/b.py':[['x',1.]]},.1)

    def test_single_route_never_imports_generation_or_structural_bonus(self):
        import subprocess
        import sys
        from hyrer.config import ROOT
        probe = """import sys
from hyrer.single import infer, supervision
for name in ('hyrer.hypothesis.generation', 'hyrer.retrieval.structure'):
    if name in sys.modules:
        raise RuntimeError(name)
"""
        subprocess.run([sys.executable,'-B','-c',probe],cwd=ROOT,check=True)

    def test_one_click_stops_if_development_lane_exits_before_freeze(self):
        from hyrer.single import workflow
        with tempfile.TemporaryDirectory() as tmp, patch.object(workflow,'RUN',Path(tmp)), \
                patch.object(workflow.subprocess,'Popen') as spawn:
            spawn.return_value.poll.return_value = 1
            spawn.return_value.wait.return_value = 1
            with self.assertRaisesRegex(ValueError,'Queue failed'):
                workflow.queues('evaluate_queue',[0,1])
            self.assertEqual(spawn.call_count,1)
            spawn.return_value.wait.return_value = 0
            with self.assertRaisesRegex(ValueError,'Development lock'):
                workflow.queues('evaluate_queue',[0])
            self.assertEqual(spawn.call_count,2)
            (Path(tmp)/'selection').mkdir()
            (Path(tmp)/'selection/frozen.json').touch()
            workflow.queues('evaluate_queue',[0,1])
            self.assertEqual(spawn.call_count,4)

    def test_filter_table_archive_preserves_pre_index_label_scope(self):
        from hyrer.single.filters import archived_classification
        audit = dict(files=1,excluded=1,labels=2,missing=['b.xml'],filtered=[],other=[],
                     unreachable=False,lost_last=False)
        row = dict(split='ghrb',dataset_row=1,files=['a.java'],excluded=['test/t.java'],
                   gold=['a.java','b.xml'],audit=audit)
        saved = dict(audit,missing=[],other=['b.xml'])
        self.assertEqual(archived_classification(row,saved),saved)
        for change in (dict(other=[]),dict(filtered=['a.java']),dict(labels=1)):
            with self.assertRaises(ValueError):
                archived_classification(row,dict(saved,**change))
        with self.assertRaises(ValueError):
            archived_classification(dict(row,split='test'),saved)
