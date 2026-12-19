import unittest
from hyrer.retrieval.candidates import rank_current_b

def rows(paths, *, tied=False):
    return [{"file_path": path, "rank": i, "score": 1.0 if tied else float(len(paths) - i)}
            for i, path in enumerate(paths, 1)]


class CurrentBRanking(unittest.TestCase):
    def test_filter_precedes_idf_and_ties_follow_original_b(self):
        # Keeping the test in IDF would lower Alpha's weight and invert the tie.
        symbols = {"testing/util.py": {"Alpha"}, "z.py": {"Alpha"}, "a.py": {"Beta"}}
        got = rank_current_b(rows(list(symbols)[::-1], tied=True),
                             rows(list(symbols), tied=True), "Alpha Beta", symbols)
        self.assertEqual(got["B"], ["z.py", "a.py"])
        self.assertEqual(got["AB"], ["z.py", "a.py"])
        self.assertEqual(got["prior"], {"z.py": .25, "a.py": .25})

    def test_refill_only_b_and_preserve_original_cutoffs(self):
        tests = ["test_entry.py", "pkg/check_test.py"]
        prod = [f"src/f{i}.py" for i in range(51)]
        b = rows(tests + prod)
        # An A refill would admit f50.py and its explicit path match into the union.
        a = rows(tests + prod[:48] + [prod[50]] + prod[48:50])
        got = rank_current_b(a, b, prod[50], dict.fromkeys(tests + prod, ()))
        self.assertEqual(got["B"], prod[:50])
        self.assertEqual(got["AB"], prod[:50])
        self.assertAlmostEqual(got["prior"][prod[0]], .5 * (47 / 49 + 1))
        for path in prod[47:50]:
            self.assertEqual(got["prior"][path], 0)

    def test_all_test_head_falls_back_to_eligible_scores(self):
        paths = [f"tests/{i}.py" for i in range(50)] + ["x.py", "y.py"]
        got = rank_current_b(rows(paths), rows(paths), "", dict.fromkeys(paths, ()))
        self.assertEqual(got["prior"], {"x.py": .5, "y.py": 0.})

    def test_no_eligible_files(self):
        test_rows = rows(["tests/util.py", "test_main.py"])
        self.assertEqual(rank_current_b(test_rows, test_rows, "", {}),
                         {"B": [], "AB": [], "prior": {}})

    def test_inconsistent_inputs_are_rejected(self):
        paths = ["x.py", "y.py"]
        unordered = rows(paths)
        unordered[1]["score"] = 2.
        for malformed in (unordered, rows(paths[:1]), rows(["x.py", "x.py"])):
            with self.subTest(b=malformed), self.assertRaises(ValueError):
                rank_current_b(rows(paths), malformed, "", dict.fromkeys(paths, ()))
