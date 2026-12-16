"""Scope invariants independent of any historical labels, GPU or experiment cache."""
import math
import unittest

import numpy as np

from bug_localization.lightweight_hypothesis import normalize
from bug_localization.nof_reference import rank_nof
from bug_localization.rghr3_plain import rank_plain_clip
from bug_localization.rghr import test_role, unit
from bug_localization.rghr3 import Pool, support, take
from bug_localization.rghr3_inventory import inventory
from bug_localization.rghr3_calibrate import calibration
from bug_localization.rghr3_controls import matched
from bug_localization.rghr3_transfer import mirrored, transfer


def rows(paths):
    return [dict(file_path=p, rank=i + 1, score=1. - i / len(paths)) for i, p in enumerate(paths)]


def fixture(paths, edges=(), a_order=None):
    a, b = rows(a_order or paths), rows(paths)
    logic = {p: (13 * i + 7) % 31 for i, p in enumerate(paths)}
    symbols = {p: ["identifier" + str(i)] for i, p in enumerate(paths)}
    report = "identifier1 returns identifier8"
    calls = [(paths[i], paths[j]) for i, j in edges]
    args = (a, b, logic, calls, report, symbols)
    x = dict(meta=dict(position=7), paths=paths, edges=edges, h=[v["score"] for v in b],
             views=dict(L=unit(list(logic.values()))), body=report, symbols=list(symbols.values()),
             a=[normalize(a)[p] for p in paths], ar=[1 + (a_order or paths).index(p) for p in paths])
    r = Pool(x)
    ref = {"B0": r.fuse(r.head, r.h)}
    raw = r.adjust(r.head, 0., .9)
    ref["P90"] = r.fuse(take(raw, r.head), raw)
    ref["NoF"] = rank_nof(*args)
    x["reference"] = ref
    scope = dict(a_raw=[v["score"] for v in sorted(a, key=lambda t: paths.index(t["file_path"]))],
                 edges=[(u, v) for u, v in edges if not r.test[u] and not r.test[v]])
    return r, args, scope


class NoFReference(unittest.TestCase):
    def test_exclusion_uses_segments(self):
        self.assertTrue(test_role("src/TeStInG/tools.py"))
        self.assertTrue(test_role("x/validator_TEST.py"))
        self.assertFalse(test_role("src/testdata/mod.py"))
        self.assertFalse(test_role("contest.py"))

    def test_no_edges_and_no_test_roles(self):
        paths = ["a.py", "b.py", "c.py"]
        r, args, _ = fixture(paths)
        a = rank_nof(*args)
        self.assertEqual(a["B"], paths)
        self.assertEqual(a["AB"], r.references()["B0"]["AB"])
        self.assertEqual(a, rank_nof(*args, scope="UnionClip"))

    def test_short_empty_and_unchanged_a(self):
        paths = ["tests/t.py", "impl.py", "foo.py"]
        _, args, _ = fixture(paths)
        self.assertEqual(len(rank_nof(*args)["B"]), 3)
        args = (*args[:4], "", args[5])  # Isolate the normalization from identifier evidence.
        x = rank_nof(*args, scope="UnionClip")
        self.assertEqual(x["B"], paths[1:])
        self.assertEqual(set(x["AB"]), set(x["B"]))
        # A retains its original max. An A refill/recalibration would give 1 here.
        self.assertAlmostEqual(x["prior"]["impl.py"], .75)
        _, args, _ = fixture(["tests/a.py", "z_test.py"])
        self.assertEqual(rank_nof(*args, scope="UnionClip"), dict(B=[], AB=[], prior={}))

    def test_unchanged_ties(self):
        r, args, _ = fixture(["z.py", "m.py", "a.py"])
        for row in args[0] + args[1]:
            row["score"] = .5
        self.assertEqual(rank_nof(*args)["B"], r.paths)
        self.assertEqual(rank_nof(*args, scope="UnionClip")["B"], r.paths)

    def test_clipped_fillers_take_no_bonus(self):
        paths = ["tests/test_q.py"] + [f"p{i}.py" for i in range(58)]
        r, args, _ = fixture(paths, [(1, 50), (3, 51)])
        result = rank_nof(*args, scope="UnionClip", explain=True)
        self.assertEqual(result["B"], paths[1:51])
        last = result["evidence"][paths[50]]
        self.assertFalse(last["core"])
        self.assertEqual(last["weight"], 1.)
        self.assertEqual(last["b_score"], 0.)
        self.assertEqual(last["bonus"], 0.)
        self.assertEqual(set(rank_nof(*args)["B"]), set(r.paths[:50]))

    def test_all_test_head_fallback(self):
        paths = [f"test_{i}.py" for i in range(50)] + ["x.py", "a.py"]
        _, args, _ = fixture(paths)
        val = rank_nof(*args, scope="UnionClip", explain=True)
        self.assertEqual(val["B"], ["x.py", "a.py"])
        self.assertTrue(val["evidence"]["x.py"]["fallback"])
        self.assertEqual(val["evidence"]["x.py"]["b_score"], 1.)

    def test_dedup_and_induced_degrees(self):
        r, args, _ = fixture(["test_a.py", "a.py", "b.py", "c.py"], [(0, 1), (2, 1), (2, 3)])
        audit = rank_nof(*args, explain=True)["evidence"]
        prod = rank_nof(*args, scope="UnionClip", explain=True)["evidence"]
        self.assertEqual(audit["a.py"]["caller"], "test_a.py")
        self.assertEqual(prod["a.py"]["caller"], "b.py")
        self.assertAlmostEqual(prod["a.py"]["weight"], 1 / math.sqrt(1 + math.log(2)))
        args[3].extend([("a.py", "a.py"), ("test_a.py", "a.py")])
        self.assertEqual(audit, rank_nof(*args, explain=True)["evidence"])

    def test_unknown_scope_unsorted_and_misaligned_inputs(self):
        _, args, _ = fixture(["a.py", "b.py"])
        with self.assertRaises(ValueError):
            rank_nof(*args, scope="automatic")
        args[3].append(("b.py", "absent.py"))
        with self.assertRaises(ValueError):
            rank_nof(*args)
        args[3].clear()
        args[0][0]["score"] = 0.
        with self.assertRaises(ValueError):
            rank_nof(*args)
        args[0][0]["score"] = 1.
        args[2]["b.py"] = float("nan")
        with self.assertRaises(ValueError):
            rank_nof(*args)
        del args[2]["b.py"]
        with self.assertRaises(ValueError):
            rank_nof(*args)


class ExclusionControls(unittest.TestCase):
    def setUp(self):
        self.paths = [("tests/test_" if i % 3 == 0 else "src/") + f"f{i}.py" for i in range(105)]
        self.edges = [(i, (i + j) % 105) for i in range(80) for j in (1, 2, 4)]
        self.r, self.args, self.scope = fixture(self.paths, self.edges, self.paths[::-1])

    def test_graph_no_edges(self):
        weight, caller = support([], 4)
        np.testing.assert_array_equal(weight, 0)
        np.testing.assert_array_equal(caller, -1)

    def test_filter_only_b_permits_a_reentry(self):
        values = self.r.exclusion()
        self.assertEqual(values["FilterB"]["B"], values["FilterBoth"]["B"])
        self.assertTrue(any(map(test_role, values["FilterB"]["AB"])))
        self.assertFalse(any(map(test_role, values["FilterBoth"]["AB"])))
        self.assertLess(len(values["OutputOnly"]["AB"]), 50)
        self.assertEqual(len(values["RemoveAll"]["AB"]), 50)

    def test_same_scope_and_budget(self):
        expected = rank_nof(*self.args, scope="UnionClip")
        inv, _ = inventory(self.r, self.scope)
        calibrated, _ = calibration(self.r)
        controls, _ = matched(self.r, draws=2)
        test_scores, _ = transfer(self.r)
        self.assertEqual(inv["PostClip"]["AB"], calibrated["Clip"]["AB"])
        self.assertEqual(inv["UnionClip"], controls["UnionClip"])
        self.assertEqual(inv["UnionClip"], test_scores["UnionClip"])
        self.assertEqual(inv["PostFull"], self.r.exclusion()["RemoveAll"])
        for key in ("B", "AB"):
            self.assertEqual(expected[key], inv["UnionClip"][key])
        for p, value in expected["prior"].items():
            self.assertAlmostEqual(value, inv["UnionClip"]["prior"][p])
        for run in (inv, controls, test_scores):
            for name, result in run.items():
                if name in ("B0", "P90", "NoF"):
                    continue
                self.assertEqual(set(result["B"]), set(expected["B"]))
                self.assertEqual(len(set(result["AB"])), 50)
                self.assertFalse(any(map(test_role, result["AB"])))

    def test_ambiguous_mirror_rejected(self):
        stem = dict(foo=["x/foo.py", "src/y/foo.py"])
        self.assertIsNone(mirrored("tests/test_foo.py", stem))
        self.assertEqual(mirrored("tests/y/foo_test.py", stem), "src/y/foo.py")
        self.assertIsNone(mirrored("tests/__init__.py", {"__init__": ["src/__init__.py"]}))
        self.assertIsNone(mirrored("tests/test_foo.txt", stem))

    def test_same_test_must_witness_both_conditions(self):
        paths = ["tests/test_a.py", "tests/test_b.py", "src/a.py", "src/b.py", "src/c.py"]
        r, _, _ = fixture(paths, [(0, 3), (1, 2)])
        _, trace = transfer(r)
        self.assertEqual(trace["counts"]["TestPair"]["supported"], 0)
        self.assertEqual(trace["counts"]["TestCall"]["supported"], 2)
        self.assertEqual(trace["counts"]["TestName"]["supported"], 2)

    def test_plain_api_needs_no_logic_or_graph(self):
        a, b, _, _, report, symbols = self.args
        got = rank_plain_clip(a, b, report, symbols)
        expected = inventory(self.r, self.scope)[0]["UnionPlainClip"]
        self.assertEqual(got, expected)

    def test_reference_comparison_rejects_drift(self):
        self.r.x["reference"]["NoF"]["B"] = []
        with self.assertRaises(ValueError):
            self.r.references()
