"""Scoring-cache and Max-head boundaries without loading a GPU model."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/experiments")]
from run_bounded_c_full_swe import complete_scores, model_compatible


MAX_CONFIG = {"stage": "max"}
JOINT_CONFIG = {"stage": "joint"}


def score(value):
    return {"score": value, "probability": .5, "input_tokens": 20}


def incremental_case():
    files = [f"f{i:02d}.py" for i in range(12)]
    documents = [{"chunk_id": f"c{i:02d}", "file_path": path,
                  "embedding_text": f"evidence {i}", "start_line": 1, "end_line": 2}
                 for i, path in enumerate(files)]
    documents.append({"chunk_id": "c00extra", "file_path": files[0],
                      "embedding_text": "extra fragment", "start_line": 4, "end_line": 5})
    ids = {path: [f"c{i:02d}"] for i, path in enumerate(files)}
    ids[files[0]].append("c00extra")
    cached = {f"c{i:02d}": score(10. if i <= 1 else 10.-i) for i in range(11)}
    cached["c00extra"] = score(-100.)
    return {
        "status": "ok", "mode": "incremental", "query": "original report",
        "ab_order": files, "documents": documents, "chunk_ids": ids,
        "cached_chunk_scores": cached,
        "cached_joint_scores": {files[0]: score(100.), files[10]: score(777.)},
        "prior": {path: i / 10 for i, path in enumerate(files)},
    }


class BoundedCFullSWETests(unittest.TestCase):
    def no_call(self, *args):
        raise AssertionError("The model must not be called")

    def test_legacy_and_upstream_failure_never_invoke_model(self):
        cached = {"base": ["a.py", "b.py"], "z": [3., 2.],
                  "u": [1., -1.], "p": [.4, .8]}
        result = complete_scores({"status": "ok", "mode": "legacy_cached", "cached_result": cached,
                                  "ab_order": ["a.py", "b.py"]},
                                 self.no_call, MAX_CONFIG, JOINT_CONFIG)
        for key, value in cached.items():
            self.assertEqual(result[key], value)
        self.assertEqual(result["score_counts"]["fresh_max"], 0)
        self.assertEqual(result["score_counts"]["fresh_joint"], 0)
        failed = complete_scores({"status": "failed"}, self.no_call, MAX_CONFIG, JOINT_CONFIG)
        for key in ("base", "z", "u", "p"):
            self.assertEqual(failed[key], [])
        self.assertEqual(sum(failed["score_counts"].values()), 0)

    def test_only_missing_chunks_and_new_max_head_joint_packets_are_scored(self):
        item = incremental_case()
        original = deepcopy(item)
        calls = []
        def fake(query, documents, config):
            calls.append((query, list(documents), config))
            if config == MAX_CONFIG:
                return [score(30.) for _ in documents]
            return [score(int(document.splitlines()[0][7:9]) + .25) for document in documents]
        result = complete_scores(item, fake, MAX_CONFIG, JOINT_CONFIG)
        self.assertEqual(item, original, "The shared prepared cache must remain immutable")
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0], ("original report", ["evidence 11"], MAX_CONFIG))
        self.assertEqual(calls[1][0], "original report")
        joint_files = [document.splitlines()[0].removeprefix("File: ") for document in calls[1][1]]
        self.assertEqual(joint_files, [f"f{i:02d}.py" for i in range(1, 9)] + ["f11.py"])
        self.assertNotIn("f10.py", result["joint_scores"], "An old cached packet outside the new head is not used")
        self.assertEqual(result["base"], ["f11.py"] + item["ab_order"][:11])
        self.assertEqual(result["base"][1:3], ["f00.py", "f01.py"], "Max ties retain AB order")
        self.assertEqual(result["z"][:3], [30., 10., 10.])
        self.assertEqual(result["u"][1], 100.)
        self.assertEqual(result["p"], [item["prior"][path] for path in result["base"][:10]])
        self.assertEqual(result["score_counts"],
                         {"reused_max": 12, "fresh_max": 1, "reused_joint": 1, "fresh_joint": 9})
        self.assertEqual(set(result["joint_packets_sha256"]), set(result["base"][:10]))
        self.assertTrue(all(len(value) == 64 for value in result["joint_packets_sha256"].values()))

    def test_fully_cached_incremental_case_never_invokes_model(self):
        item = incremental_case()
        item["cached_chunk_scores"]["c11"] = score(-20.)
        item["cached_joint_scores"] = {path: score(i) for i, path in enumerate(item["ab_order"])}
        result = complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)
        self.assertEqual(result["base"], item["ab_order"])
        self.assertEqual(result["score_counts"],
                         {"reused_max": 13, "fresh_max": 0, "reused_joint": 10, "fresh_joint": 0})

    def test_missing_or_duplicate_selected_inputs_stop_before_inference(self):
        for mutation in ("missing", "duplicate", "unexpected_cache"):
            item = incremental_case()
            if mutation == "missing":
                item["documents"].pop()
            elif mutation == "duplicate":
                item["documents"].append(deepcopy(item["documents"][0]))
            else:
                item["cached_chunk_scores"]["not-selected"] = score(1.)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)

    def test_cross_file_chunk_binding_and_duplicate_ab_files_are_rejected(self):
        item = incremental_case()
        item["chunk_ids"]["f00.py"][0], item["chunk_ids"]["f01.py"][0] = "c01", "c00"
        with self.assertRaises(ValueError):
            complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)
        item = incremental_case()
        item["ab_order"].append(item["ab_order"][0])
        with self.assertRaises(ValueError):
            complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)

    def test_invalid_legacy_head_is_rejected_without_model_call(self):
        cached = {"base": ["a.py", "b.py"], "z": [3., 2.],
                  "u": [1., -1.], "p": [.4, .8]}
        for change in ({"z": [3.]}, {"u": [float("nan"), 0.]}, {"base": ["a.py", "a.py"]}):
            item = {"status": "ok", "mode": "legacy_cached", "ab_order": ["a.py", "b.py"],
                    "cached_result": cached | change}
            with self.subTest(change=change), self.assertRaises(ValueError):
                complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)

    def test_incomplete_and_nonfinite_fresh_scores_are_rejected(self):
        def fake_max(values):
            def fake(query, documents, config):
                return values if config == MAX_CONFIG else [score(0.) for _ in documents]
            return fake
        for values in ([], [score(float("nan"))], [score(float("inf"))]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                complete_scores(incremental_case(), fake_max(values), MAX_CONFIG, JOINT_CONFIG)
        for joint_values in ([], [score(float("nan"))] * 9):
            def fake(query, documents, config):
                return [score(30.)] if config == MAX_CONFIG else joint_values
            with self.subTest(joint_values=joint_values), self.assertRaises(ValueError):
                complete_scores(incremental_case(), fake, MAX_CONFIG, JOINT_CONFIG)

    def test_cached_nonfinite_scores_are_rejected(self):
        item = incremental_case()
        item["cached_chunk_scores"]["c11"] = score(-20.)
        item["cached_chunk_scores"]["c00"]["score"] = float("nan")
        with self.assertRaises(ValueError):
            complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)
        item = incremental_case()
        item["cached_chunk_scores"]["c11"] = score(-20.)
        item["cached_joint_scores"] = {path: score(0.) for path in item["ab_order"]}
        item["cached_joint_scores"]["f00.py"]["score"] = float("inf")
        with self.assertRaises(ValueError):
            complete_scores(item, self.no_call, MAX_CONFIG, JOINT_CONFIG)

    def test_model_identity_change_is_not_silently_accepted(self):
        reference = {"files_sha256": {"model": "abc"}, "dtype": "bf16", "gpu": "4090"}
        model_compatible(deepcopy(reference), reference)
        with self.assertRaisesRegex(ValueError, "dtype"):
            model_compatible(reference | {"dtype": "fp32"}, reference)


if __name__ == "__main__":
    unittest.main()
