import csv
import json
from pathlib import Path
from statistics import mean
import unittest

from hyrer.paths import ROOT
from hyrer.evaluation.protocol import SWEProtocol, score_ranking
from hyrer.evaluation.tables import build_tables, METRICS, read_csv


class EvaluationTests(unittest.TestCase):
    def test_ghrb_keeps_full_denominator_and_rejects_missing_rows(self):
        from hyrer.evaluation.ghrb import summarize_ghrb
        selection=json.loads((ROOT/'data/splits/ghrb.json').read_text())
        rows=[dict(r,status='failed') for r in selection['samples']]
        result=summarize_ghrb(rows)
        self.assertEqual((result['reports'],result['failed']),(134,134))
        self.assertEqual(result['metrics']['MAP@10'],0.)
        with self.assertRaises(ValueError):summarize_ghrb(rows[:-1])

    def test_split_counts_partition_and_no_duplicate_queries(self):
        protocol=SWEProtocol()
        self.assertEqual(protocol.counts,dict(train=600,validation=400,test=1294))
        rows=[r for split in protocol.counts for r in protocol.reports(split)]
        self.assertEqual(sorted(r['position'] for r in rows),list(range(1,2295)))
        for split in protocol.counts:
            manifest=protocol.selection_manifest(split)
            self.assertEqual([r['position'] for r in manifest['samples']],list(range(1,protocol.counts[split]+1)))

    def test_all_gold_denominator_and_failure_contract(self):
        self.assertAlmostEqual(score_ranking('ok',['a','c','b'],['a','b','missing'])['MAP@10'],5/9)
        self.assertTrue(all(v==0 for v in score_ranking('failed',[],['a']).values()))
        for status,ranking in [('pending',[]),('failed',['a'])]:
            with self.assertRaises(ValueError):score_ranking(status,ranking,['a'])

    def test_summary_rejects_missing_duplicate_pending_reports(self):
        protocol=SWEProtocol()
        rows=[dict(r,status='failed') for r in protocol.reports('test')]
        actual=protocol.summarize('test',rows)
        self.assertEqual(actual['failed'],1294)
        self.assertEqual(actual['metrics']['MAP@10'],0)
        for values in [rows[:-1],rows[:-1]+[rows[0]],[dict(rows[0],status='pending')]+rows[1:]]:
            with self.assertRaises(ValueError):protocol.summarize('test',values)

    def test_public_single_seed_metrics_recompute_from_report_rows(self):
        definition=json.loads((ROOT/'configs/checkpoint.json').read_text())
        for split in ('test','validation'):
            rows=read_csv(ROOT/f'results/rq2/loss-{split}-cases.csv')
            self.assertEqual(len(rows),definition['results'][split]['reports'])
            expected={r['dataset_row'] for r in SWEProtocol().reports(split)}
            self.assertEqual({int(r['dataset_row']) for r in rows},expected)
            for metric in METRICS:
                value=mean(float(r['E5_20261203_'+metric]) for r in rows)
                self.assertAlmostEqual(value,definition['results'][split]['metrics'][metric],places=12)

    def test_locagent_verified_scope_scores_and_failures(self):
        report=json.loads((ROOT/'results/rq1/locagent-test1294.json').read_text())
        receipt=json.loads((ROOT/'results/rq1/locagent-verification.json').read_text())
        rows=read_csv(ROOT/'results/rq1/locagent-test-cases.csv')
        self.assertEqual((receipt['status'],receipt['scope'],receipt['full_run_audited']),('passed','frozen_test1294',False))
        self.assertEqual(len(rows),1294)
        self.assertEqual(sum(r['status']=='failed' for r in rows),448)
        self.assertEqual({int(r['dataset_row']) for r in rows},{r['dataset_row'] for r in SWEProtocol().reports('test')})
        for metric in METRICS:
            self.assertAlmostEqual(mean(float(r[metric]) for r in rows),report['metrics'][metric],places=12)
            self.assertTrue(all(float(r[metric])==0 for r in rows if r['status']=='failed'))

    def test_generated_tables_match_versioned_evidence(self):
        result=build_tables(check=True)
        self.assertGreater(result['table_rows'],0)
