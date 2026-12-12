import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments'),str(ROOT/'scripts/analysis')]
from run_beetlebox500 import select_samples,project_partitions,shard,checkpoint
import evaluate_beetlebox500 as E
import audit_beetlebox500 as A


class BeetleBox500Tests(unittest.TestCase):
    def test_sampling_ignores_labels_and_balances_projects(self):
        data=[{'repo_name':f'org/p{p}','issue_id':i,'before_fix_sha':f'{i:040x}',
               'language':['python','java','javascript'][p//2],'updated_files':repr(['gold'])} for p in range(6) for i in range(10)]
        chosen=select_samples(data,12)
        changed=[r|{'updated_files':repr(['different','labels'])} for r in data]
        self.assertEqual([i for i,_ in chosen],[i for i,_ in select_samples(changed,12)])
        self.assertEqual({r['repo_name']:sum(v['repo_name']==r['repo_name'] for _,v in chosen) for _,r in chosen},dict.fromkeys([f'org/p{i}' for i in range(6)],2))
        dev=project_partitions(chosen,['org/p0']);self.assertIn('org/p0',dev);self.assertEqual(len(dev),3)

    def test_shards_preserve_duplicate_queries_and_shared_snapshots(self):
        a={'position':1,'body':'same','repository':'org/repo','before_fix_sha':'a'*40}
        b=a|{'position':2}
        self.assertEqual(shard(a,'generate'),shard(b,'generate'))
        self.assertEqual(shard(a,'retrieve'),shard(b,'retrieve'))
        self.assertNotEqual(shard(a,'rerank'),shard(b,'rerank'))

    def test_adjustment_gate_requires_gain_and_no_head_regression(self):
        coefficients=[(.5,.5,.25,4),(.25,.5,.5,4)]
        matrix=np.zeros((10,2,8));matrix[:,:,2]=.5;matrix[:,:,4]=1;matrix[:,0,0]=.5;matrix[:,1,0]=.52
        folds=np.arange(10)%5
        self.assertTrue(E.select_adjustment(matrix,folds,coefficients,coefficients[0])['accepted_on_development'])
        matrix[:,1,2]=.4
        self.assertFalse(E.select_adjustment(matrix,folds,coefficients,coefficients[0])['accepted_on_development'])
        matrix[:,1,2]=.5;matrix[:,1,0]=.503
        self.assertFalse(E.select_adjustment(matrix,folds,coefficients,coefficients[0])['accepted_on_development'])

    def fixture(self,out,validation_gold):
        p={'default_coefficients':[.5,.5,.25,4],'ab_alphas':[.25,.5], 'anchor_weights':[0,.5],
           'packet_weights':[0,.25,.5,.75],'prior_weights':[0,4],
           'primary_contrasts':['default_minus_Max_all500','default_minus_joint_without_prior_all500','selected_minus_default_validation']}
        rows=[];ranks=[{'rank':1,'file_path':'a','score':2.},{'rank':2,'file_path':'b','score':1.}]
        for i in range(1,15):
            row={'position':i,'dataset_row':i,'repository':f'org/project{i}','issue_id':i,'before_fix_sha':'a'*40,
                 'language':'python','gold':['b'] if i<=10 else [validation_gold],'partition':'development' if i<=10 else 'validation','fold':(i-1)%5 if i<=10 else None}
            rows.append(row)
            item={'status':'ok','a':ranks,'b':ranks,'anchor':{'a':0.,'b':1.},'ids':{'a':['ca'],'b':['cb']},
                  'documents':[{'chunk_id':'ca'},{'chunk_id':'cb'}],**{k:row[k] for k in ('position','repository','before_fix_sha')}}
            scores={'status':'ok','max':{'a':1.,'b':0.},'joint':{'a':0.,'b':2.},'chunk_scores':{'ca':1.,'cb':0.}}
            if i==14:item=scores={'status':'failed'}
            for part,record in [('generation',{'status':item['status']}),('inputs',item),('scores',scores)]:checkpoint(out/part/f'{i:04d}.json',record,part)
        (out/'protocol.json').write_text(json.dumps(p))
        with patch.object(E,'load',return_value=(p,rows)),contextlib.redirect_stdout(io.StringIO()):E.evaluate(out)
        with patch.object(A,'load',return_value=(p,rows)),contextlib.redirect_stdout(io.StringIO()):A.audit(out)
        audit=json.loads((out/'independent_audit.json').read_bytes());self.assertEqual(audit['independent_method_rankings'],106)
        return json.loads((out/'analysis/frozen_choice.json').read_bytes()),json.loads((out/'analysis/summary.json').read_bytes())

    def test_validation_cannot_select_adjustment_and_fixed_full_cohort_is_retained(self):
        with tempfile.TemporaryDirectory() as folder:
            a=Path(folder)/'a';b=Path(folder)/'b';a.mkdir();b.mkdir()
            first,ms=self.fixture(a,'a');second,other=self.fixture(b,'b')
            for key in ('accepted_on_development','selected','development_best_candidate','gates','OOF_candidate','fold_choices'):
                self.assertEqual(first[key],second[key])
            self.assertEqual(ms['fixed_all500']['ABC_default']['n'],14)
            self.assertEqual(ms['reserved_validation']['selected']['n'],4)
            self.assertEqual(ms['failed_reports'],1)


if __name__=='__main__':unittest.main()
