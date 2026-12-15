"""Denominator and completion rules for the six-way Java comparison."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/analysis"))
from report_ghrb_java import NAMES, ranking_metrics, summarize


def ok(row, hit):
    return {"dataset_row": row, "status": "ok",
            **{f"metrics_at_{k}": ranking_metrics(["A.java" if hit else "B.java"], ["A.java"], k)
               for k in (5, 10)}}


class GHRBJavaReportTests(unittest.TestCase):
    def test_failure_is_distinct_from_a_valid_miss(self):
        outcomes = {k: [ok(0, True), ok(1, False), ok(2, True)] for k in NAMES}
        outcomes["igsil"][2] = {"dataset_row": 2, "status": "failed", "error": "Context overflow"}
        report = summarize(outcomes, 3, set(NAMES))
        self.assertEqual(report["common_success_rows"], [0, 1])
        method = report["methods"]["igsil"]
        self.assertEqual(method["successful"], 2)
        self.assertEqual(method["success_only"]["metrics_at_10"]["MAP@10"], .5)
        self.assertEqual(method["all_reports"]["metrics_at_10"]["MAP@10"], 1 / 3)
        self.assertEqual(report["methods"]["bm25"]["common_success"]["metrics_at_10"]["Top-1"], .5)
        self.assertEqual(report["methods"]["bm25"]["all_reports"]["metrics_at_10"]["Top-1"], 2 / 3)

    def test_unfinished_or_unaudited_has_no_final_score(self):
        outcomes = {k: [ok(0, True)] for k in NAMES}
        outcomes["agentless"] = []
        report = summarize(outcomes, 1, set(NAMES) - {"genloc", "agentless"})
        self.assertIsNone(report["common_success_rows"])
        self.assertIsNone(report["methods"]["agentless"]["all_reports"])
        self.assertIsNone(report["methods"]["genloc"]["success_only"])
        self.assertEqual(report["methods"]["agentless"]["pending"], 1)
        with self.assertRaises(ValueError):
            summarize(outcomes, 1, set(NAMES))

    def test_duplicates_and_unknown_cases_cannot_be_counted(self):
        for ids in ((0, 0), (0, 2)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                summarize({k: [ok(i, True) for i in ids] for k in NAMES}, 2, set(NAMES))


if __name__ == "__main__":
    unittest.main()
