import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts/experiments')]
from run_bench4bl_coefficients import CachedCorpusEmbedder,checkpoint
SPEC=importlib.util.spec_from_file_location('bench_eval',ROOT/'scripts/analysis/evaluate_bench4bl_coefficients.py')
M=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(M)
AUDIT_SPEC=importlib.util.spec_from_file_location('bench_audit',ROOT/'scripts/analysis/audit_bench4bl_coefficients.py')
AUDIT=importlib.util.module_from_spec(AUDIT_SPEC);AUDIT_SPEC.loader.exec_module(AUDIT)


class BenchCoefficientChecks(unittest.TestCase):
    def test_code_cache_reads_checked_vectors_and_never_silently_recomputes(self):
        db=sqlite3.connect(':memory:');db.execute('CREATE TABLE vectors (key TEXT,data BLOB,checksum TEXT)')
        raw=np.array([1,0],dtype='<f4').tobytes();key=hashlib.sha256(b'code').hexdigest()
        db.execute('INSERT INTO vectors VALUES (?,?,?)',(key,raw,hashlib.sha256(raw).hexdigest()))
        encoder=CachedCorpusEmbedder.__new__(CachedCorpusEmbedder)
        encoder.previous=db;encoder.dimension=2;encoder.required_cached=True;encoder.old_hits=0
        np.testing.assert_array_equal(encoder.encode(['code','code']),[[1,0],[1,0]])
        with self.assertRaisesRegex(ValueError,'Missing warmed'):encoder.encode(['not cached'])
        db.execute('UPDATE vectors SET checksum=?',('wrong',))
        with self.assertRaisesRegex(ValueError,'checksum'):encoder.encode(['code'])
        db.close()

    def run_fixture(self,out,test_gold):
        p={'ab_alphas':[0,.5,1],'anchor_weights':[0,.5],'packet_weights':[0,.25,.5,1],
           'raw_prior_weights':[0,4],'normalized_prior_weights':[0,1/3,.5,1],
           'default_coefficients':[.5,.5,.25,4],'historical_raw_transfer':[0,1,.7,6]}
        rows=[];ranks=[{'rank':1,'file_path':'a','score':2.},{'rank':2,'file_path':'b','score':1.}]
        for i in range(1,15):
            row={'position':i,'repository':f'project{i}','issue_id':i,'before_fix_sha':'a'*40,
                 'source_revision_role':'author_release','gold':['b'] if i<=10 else [test_gold],
                 'unresolved_gold_count':0,'partition':'development' if i<=10 else 'test','fold':(i-1)%5 if i<=10 else None}
            rows.append(row)
            item={'status':'ok','a':ranks,'b':ranks,'anchor':{'a':0.,'b':1.},'ids':{'a':['ca'],'b':['cb']},
                  'documents':[{'chunk_id':'ca'},{'chunk_id':'cb'}]}
            scores={'status':'ok','max':{'a':1.,'b':0.},'joint':{'a':0.,'b':2.},'chunk_scores':{'ca':1.,'cb':0.}}
            if i==14:item=scores={'status':'failed'}
            checkpoint(out/'generation'/f'{i:04d}.json',{'status':item['status']},'generation')
            checkpoint(out/'inputs'/f'{i:04d}.json',item,'input');checkpoint(out/'scores'/f'{i:04d}.json',scores,'score')
        (out/'protocol.json').write_text(json.dumps(p));tp=out/'historical_transfer.json'
        tp.write_text(json.dumps({'normalized':[.5,.5,.5,1/3],'analysis_code_sha256':M.sha256_file(Path(M.__file__))}))
        tp.with_suffix('.sha256').write_text(M.sha256_file(tp)+'\n')
        with patch.object(M,'load',return_value=(p,rows)),contextlib.redirect_stdout(io.StringIO()):M.evaluate(out)
        with patch.object(AUDIT,'load',return_value=(p,rows)),contextlib.redirect_stdout(io.StringIO()):AUDIT.main(out)
        self.assertEqual(json.loads((out/'independent_audit.json').read_bytes())['test_method_rankings'],24)
        return json.loads((out/'analysis/frozen_choice.json').read_bytes()),json.loads((out/'analysis/summary.json').read_bytes())

    def test_full_selection_and_evaluation_never_fit_test_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            a=Path(temp)/'a';b=Path(temp)/'b';a.mkdir();b.mkdir()
            one,metrics=self.run_fixture(a,'a');two,other=self.run_fixture(b,'b')
            for key in ('selected_family','fitted','OOF_MAP','strategy','AB_initial_choice','stability'):
                self.assertEqual(one[key],two[key])
            self.assertEqual(metrics['failures']['test'],1)
            self.assertEqual(metrics['default']['n'],4)
            self.assertLessEqual(metrics['strategy']['Top1'],.75)


if __name__=='__main__':unittest.main()
