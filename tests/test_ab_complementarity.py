import json
import unittest

from scripts.analysis.ab_complementarity import summarize
from scripts.analysis.analyze_top50_complementarity import case as historical_case


class ComplementarityTests(unittest.TestCase):
    def test_failure_retains_a_only_in_diagnostic_union(self):
        cases = [
            dict(position=1, gold=["a", "b", "absent"], status="ok",
                 rankings=dict(A=["a", "c"], B=["b", "c"], AB=["a", "b", "c"],
                               no_structure=["c", "b", "a"])),
            dict(position=2, gold=["x"], status="failed",
                 rankings=dict(A=["x"], B=[], AB=[], no_structure=[])),
        ]
        summary, rows = summarize(cases, "B")
        json.dumps((summary, rows), allow_nan=False)
        self.assertEqual(summary["paired_hits"], dict(both=1, A_only=0, B_only=0, neither=0))
        self.assertEqual(summary["all_hits"]["A_only"], 1)
        self.assertEqual(summary["overlap_mean_paired"], 1)
        self.assertEqual(summary["jaccard_mean_paired"], 1/3)
        self.assertEqual(summary["b_new_gold_count_paired"], 1)
        self.assertEqual(summary["a_only_gold_count_paired"], 1)
        self.assertIsNone(rows[1]["overlap"])
        pools = summary["pools"]
        self.assertEqual(pools["union"]["hits"], 2)
        self.assertEqual(pools["filtered_union"]["hits"], 1)
        self.assertEqual(pools["AB"]["lost_vs_A"], 1)
        self.assertEqual(pools["AB"]["mean_recall"], 1/3)
        self.assertEqual(pools["AB"]["mean_size"], 1.5)

    def test_original_a_and_filtered_union_use_different_scopes(self):
        case = dict(position=1, gold=["a.py", "tests/b.py"], status="ok",
                    rankings=dict(A=["tests/b.py", "a.py"], B=["c.py"], AB=["a.py", "c.py"],
                                  no_structure=["c.py", "a.py"]))
        pools = summarize([case], "B")[0]["pools"]
        self.assertEqual(pools["A50"]["mean_recall"], 1)
        self.assertEqual(pools["filtered_union"]["mean_recall"], .5)
        self.assertEqual(pools["AB"]["rescued_vs_B"], 1)
        case["rankings"]["AB"].append("tests/b.py")
        with self.assertRaises(ValueError):
            summarize([case], "B")

    def test_historical_mixing_respects_order_and_fifty_file_budget(self):
        a = [str(i) for i in range(50)]
        b = a[:39] + ["extra"] + a[39:49]
        cases = [dict(position=1, status="ok", gold=["49", "extra"], rankings=dict(A=a, H0=b)),
                 dict(position=2, status="failed", gold=["x"], rankings=dict(A=["x"], H0=[]))]
        summary, rows = summarize(cases, "H0")
        self.assertEqual(rows[0]["union_size"], 51)
        self.assertEqual(rows[0]["B40_Afill_size"], 50)
        self.assertEqual(rows[0]["B40_Afill_gold"], 1)
        self.assertEqual(rows[0]["A40_Bfill_gold"], 1)
        self.assertEqual(rows[1]["A40_Bfill_size"], 0)
        self.assertEqual(summary["paired_hits_top10"]["neither"], 1)
        self.assertEqual(summary["paired_hits"]["both"], 1)
        self.assertEqual(summary["top10_overlap_mean_paired"], 10)
        self.assertEqual(summary["pools"]["B40_Afill"]["mean_recall"], .25)

    def test_rejects_invalid_rankings_and_unfinished_cases(self):
        for status, b in (("pending", []), ("failed", ["x"]), ("ok", ["x", "x"])):
            case = dict(position=1, gold=["x"], status=status, rankings=dict(A=["x"], H0=b))
            with self.subTest(status=status), self.assertRaises(ValueError):
                summarize([case], "H0")

    def test_truncated_lists_preserve_historical_full_inventory_statistics(self):
        for size in (12, 83):
            a = [f"f{i}" for i in range(size)]
            b = a[::-1]
            sample = dict(position=1, dataset_row=0, repository="repo", issue_id=1)
            gold = {a[0], a[-1], "absent"}
            expected = historical_case(sample, a, b, gold, True)
            replay = dict(**sample, status="ok", gold=sorted(gold), rankings=dict(A=a[:50], H0=b[:50]))
            summary, (row,) = summarize([replay], "H0")
            for name in summary["pools"]:
                self.assertEqual(row[name + "_recall"], expected[name + "_recall"])
            for key in ("overlap", "jaccard", "top10_overlap", "b_new_gold", "a_only_gold"):
                self.assertEqual(row[key], expected[key])
