import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts/analysis")]
import evaluate_bounded_c_full_swe as evaluation
from evaluate_bounded_c_full_swe import METHODS, evaluated_method, verify_scored_inputs


class FullBoundedCEvaluationTests(unittest.TestCase):
    def test_report1431_minmax_prior_ablation_preserves_exact_mathematical_tie(self):
        z = [4.75, 4.625, 4.25, 3.3125, 3.125, 2.0625, 1.375, 1.375, 1.25, 1.0]
        u = [3.25, 3.75, .375, 3.75, 1.4375, .875, -1.0625, -1.5625, -4.375, .875]
        p = [.8242280862336943, .22020021302037618, .515668018345206, .14130779137597405,
             .3481832670733273, .43785064968462856, .4871857405244925, .3126385809298401,
             .31038507874211607, .07305787685241684]
        base = [f"file-{i}" for i in range(10)]
        row = {"status": "ok", "base": base, "z": z, "u": u, "p": p}
        scores = evaluation.exact_minmax_scores(z, u, p, .5, drop=2)
        self.assertEqual(scores[7], scores[9])
        corrected = evaluation.exact_minmax_order(z, u, p, .5, drop=2).tolist()
        self.assertEqual(corrected, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8])
        float_order = evaluation.stable_order(z, u, p, "minmax", .5, drop=2).tolist()
        self.assertLess(float_order.index(9), float_order.index(7))
        difference = evaluation.minmax_float_difference(row, .5, [base[i] for i in corrected], drop=2)
        self.assertTrue(difference["changed_from_float_sort"])
        self.assertEqual(difference["exact_tie_pairs_restored"], 1)
        self.assertEqual(difference["nonzero_exact_order_corrections"], 0)
        independent_row = row | {"signals": {"z": z, "u": u, "p": p}}
        for drop in (None, 2):
            order = [base[i] for i in evaluation.exact_minmax_order(z, u, p, .5, drop=drop)]
            self.assertEqual(order, evaluation.scalar_order(independent_row, "minmax", .5, drop=drop))

    def fixture(self):
        def score(value):
            return {"score": value, "input_tokens": 50, "probability": .5}
        documents = [{"chunk_id": "cid-" + path, "file_path": path, "embedding_text": "code " + path}
                     for path in ("b", "a", "c")]
        prepared = {"position": 1, "status": "ok", "gold": ["a", "outside"],
            "partition": "remaining1794", "mode": "incremental", "query": "report",
            "ab_order": ["b", "a", "c"], "chunk_ids": {d["file_path"]: [d["chunk_id"]] for d in documents},
            "documents": documents, "cached_chunk_scores": {"cid-a": score(3.)},
            "cached_joint_scores": {"b": score(1.)}, "prior": {"b": 1., "a": .4, "c": .2}}
        packets = {}
        for doc in documents:
            packet = {"file_path": doc["file_path"], "chunk_ids": [doc["chunk_id"]],
                "document": f"File: {doc['file_path']}\n\n[Code fragment 1]\n{doc['embedding_text']}"}
            packets[doc["file_path"]] = hashlib.sha256(json.dumps(
                {"query": "report", "packet": packet}, sort_keys=True).encode()).hexdigest()
        scored = {"position": 1, "status": "ok", "gold": prepared["gold"],
            "partition": "remaining1794", "ab_order": ["b", "a", "c"], "base": ["b", "a", "c"],
            "z": [3., 3., -1.], "u": [1., 2., -2.], "p": [1., .4, .2],
            "chunk_scores": {"cid-b": score(3.), "cid-a": score(3.), "cid-c": score(-1.)},
            "joint_scores": {"b": score(1.), "a": score(2.), "c": score(-2.)},
            "joint_packets_sha256": packets,
            "score_counts": {"reused_max": 1, "fresh_max": 2, "reused_joint": 1, "fresh_joint": 2}}
        return prepared, scored

    def test_independent_max_ties_and_packet_input_binding(self):
        prepared, scored = self.fixture()
        self.assertTrue(all(verify_scored_inputs(prepared, scored).values()))
        changed = copy.deepcopy(scored)
        changed["base"] = ["a", "b", "c"]
        with self.assertRaisesRegex(ValueError, "Max-C reconstruction"):
            verify_scored_inputs(prepared, changed)
        changed = copy.deepcopy(prepared)
        changed["query"] = "different report"
        with self.assertRaisesRegex(ValueError, "input binding"):
            verify_scored_inputs(changed, scored)

    def test_reuse_and_missing_inference_cannot_be_silently_changed(self):
        prepared, scored = self.fixture()
        changed = copy.deepcopy(scored)
        del changed["chunk_scores"]["cid-c"]
        with self.assertRaisesRegex(ValueError, "inventory"):
            verify_scored_inputs(prepared, changed)
        changed = copy.deepcopy(prepared)
        changed["cached_chunk_scores"]["cid-a"]["score"] = 4.
        with self.assertRaisesRegex(ValueError, "Cached chunk"):
            verify_scored_inputs(changed, scored)
        changed = copy.deepcopy(scored)
        del changed["joint_scores"]
        with self.assertRaisesRegex(ValueError, "reconstructable"):
            verify_scored_inputs(prepared, changed)

    def test_legacy_head_signals_are_checked_directly(self):
        prepared, scored = self.fixture()
        prepared["mode"] = "legacy_cached"
        prepared["cached_result"] = {key: scored[key] for key in ("base", "z", "u", "p")}
        changed = copy.deepcopy(scored)
        changed["u"][0] += .1
        with self.assertRaisesRegex(ValueError, "cached signals"):
            verify_scored_inputs(prepared, changed)

    def test_frozen_methods_keep_missing_labels_in_ap_denominator_and_failure_zero(self):
        _, row = self.fixture()
        for name, spec in METHODS.items():
            with self.subTest(method=name):
                order, components, values = evaluated_method(row, spec)
                rank = order.index("a") + 1
                self.assertAlmostEqual(values["MAP@10"], 1 / rank / 2)
                self.assertEqual(values["Recall@10"], .5)
                if name != "raw":
                    self.assertTrue((components >= 0).all())
                    self.assertTrue((components.sum(axis=1) <= 1).all())
                failed = row | {"status": "failed", "ab_order": [], "base": [], "z": [], "u": [], "p": []}
                order, components, values = evaluated_method(failed, spec)
                self.assertFalse(order)
                self.assertFalse(any(values.values()))
                self.assertEqual(components.shape, (0, 3))

    def test_selection_and_index_are_bound_to_frozen_preparation_not_themselves(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "output"
            output.mkdir()
            selection = {"samples": [{"dataset_row": i} for i in range(600)],
                         "development_rows": list(range(500))}
            source = root / "original_selection.json"
            evaluation.save(source, selection)
            evaluation.save(output / "selection.json", selection)
            evaluation.save(output / "prepared_index.json", [{"position": 1, "sha256": "prepared"}])
            evaluation.save(output / "sources.json", {"original_selection.json": evaluation.sha256_file(source)})
            protocol = {"config": {"selection": "original_selection.json"}, "sources_manifest": "sources.json",
                "sources_manifest_sha256": evaluation.sha256_file(output / "sources.json"),
                "prepared_index_sha256": evaluation.sha256_file(output / "prepared_index.json")}
            with patch.object(evaluation, "ROOT", root):
                actual, _ = evaluation.load_frozen_cohort(output, protocol, {})
                self.assertEqual(actual, selection)
                evaluation.save(output / "selection.json", selection | {"development_rows": list(range(100, 600))})
                with self.assertRaisesRegex(ValueError, "Copied selection"):
                    evaluation.load_frozen_cohort(output, protocol, {})
                evaluation.save(output / "selection.json", selection)
                evaluation.save(output / "prepared_index.json", [{"position": 1, "sha256": "altered"}])
                with self.assertRaisesRegex(ValueError, "Immutable input"):
                    evaluation.load_frozen_cohort(output, protocol, {})

    def test_summary_statistics_and_report_interfaces_execute_together(self):
        _, row = self.fixture()
        record = row | {"methods": {}}
        for name, order in (("AB", row["ab_order"]), ("Max", row["base"])):
            record["methods"][name] = {"ranking": order, "metrics": evaluation.independent_metrics(order, row["gold"])}
        for name, spec in METHODS.items():
            order, _, values = evaluated_method(row, spec)
            ablated, _, removed = evaluated_method(row, spec, drop=2)
            record["methods"][name] = {"ranking": order, "metrics": values,
                "remove_prior": {"metrics": removed, "changed_top1": int(order[:1] != ablated[:1]),
                                 "changed_head_order": int(order[:10] != ablated[:10])}}
        records = [record, copy.deepcopy(record)]
        summaries = {"remaining1794": {method: evaluation.summary(records, method) for method in record["methods"]}}
        stats = {"remaining1794": {name + "_minus_raw": evaluation.statistics([0., 0.], ["project-a", "project-b"])
                                   for name in ("clip12", "minmax_eta05")}}
        with tempfile.TemporaryDirectory() as directory:
            evaluation.write_report(Path(directory), summaries, stats, {"status": "synthetic_test_only"})
            report = (Path(directory) / "report.md").read_text()
            self.assertIn("clip12_minus_raw", report)
            self.assertIn("synthetic_test_only", report)

    def test_bridged_scores_match_original_values_protocol_and_input(self):
        prepared, original = self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            stage = output / "scoring_stage"
            (stage / "scored").mkdir(parents=True)
            (output / "prepared").mkdir()
            input_path = output / "prepared/0001.json"
            evaluation.save(input_path, prepared)
            prepared_sha = evaluation.sha256_file(input_path)
            evaluation.save(stage / "prepared_index.json", [{"position": 1, "path": "../prepared/0001.json",
                                                               "sha256": prepared_sha}])
            evaluation.save(stage / "sources.json", {"prepared": prepared_sha})
            protocol = {"config": {"physical_gpu": 0, "clip_threshold": 12},
                        "max_config": {"batch_size": 16}, "joint_config": {"batch_size": 8},
                        "model_identity": {"weights": "frozen"}}
            stage_protocol = protocol | {"prepared_index_sha256": evaluation.sha256_file(stage / "prepared_index.json"),
                "sources_manifest": "sources.json", "sources_manifest_sha256": evaluation.sha256_file(stage / "sources.json")}
            evaluation.save(stage / "protocol.json", stage_protocol)
            stage_sha = evaluation.sha256_file(stage / "protocol.json")
            evaluation.save(stage / "model_identity.json", {"physical_gpu": 0, "identity": protocol["model_identity"]})
            original.update(prepared_sha256=prepared_sha, protocol_sha256=stage_sha, elapsed_seconds=1.5, physical_gpu=0)
            original_path = stage / "scored/0001.json"
            evaluation.save(original_path, original)
            result_sha = evaluation.sha256_file(original_path)
            original_path.with_suffix(".sha256").write_text(result_sha + "\n")
            imported = original | {"protocol_sha256": "final-parent-protocol",
                "scoring_result_file": "scoring_stage/scored/0001.json", "scoring_result_sha256": result_sha,
                "scoring_protocol_sha256": stage_sha}
            provenance = evaluation.verify_scoring_provenance(output, protocol, imported, prepared_sha, {}, {})
            self.assertEqual(provenance["execution"], "bridged")
            changed = copy.deepcopy(imported)
            changed["z"][0] += .25
            with self.assertRaisesRegex(ValueError, "inference values differ"):
                evaluation.verify_scoring_provenance(output, protocol, changed, prepared_sha, {}, {})
            changed = protocol | {"joint_config": {"batch_size": 16}}
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                evaluation.verify_scoring_provenance(output, changed, imported, prepared_sha, {}, {})
            with self.assertRaisesRegex(ValueError, "different prepared input"):
                evaluation.verify_scoring_provenance(output, protocol, imported, "changed-input", {}, {})
            self.assertEqual(evaluation.verify_scoring_provenance(output, protocol, original, prepared_sha, {}, {}),
                             {"execution": "direct", "planned_physical_gpu": 0, "actual_physical_gpu": 0})
            override = {"planned_physical_gpu": 0, "actual_physical_gpu": 1, "reason": "available GPU memory"}
            switched = stage_protocol | {"config": protocol["config"] | {"physical_gpu": 1},
                                         "execution_gpu_override": override}
            evaluation.save(stage / "protocol.json", switched)
            switched_sha = evaluation.sha256_file(stage / "protocol.json")
            evaluation.save(stage / "execution.json", {"execution_gpu_override": override,
                                                        "scoring_protocol_sha256": switched_sha})
            evaluation.save(stage / "model_identity.json", {"physical_gpu": 1, "identity": protocol["model_identity"]})
            switched_original = original | {"physical_gpu": 1, "protocol_sha256": switched_sha}
            evaluation.save(original_path, switched_original)
            switched_result_sha = evaluation.sha256_file(original_path)
            original_path.with_suffix(".sha256").write_text(switched_result_sha + "\n")
            switched_import = switched_original | {"protocol_sha256": "final-parent-protocol",
                "scoring_result_file": "scoring_stage/scored/0001.json", "scoring_result_sha256": switched_result_sha,
                "scoring_protocol_sha256": switched_sha}
            provenance = evaluation.verify_scoring_provenance(output, protocol, switched_import, prepared_sha, {}, {})
            self.assertEqual(provenance["planned_physical_gpu"], 0)
            self.assertEqual(provenance["actual_physical_gpu"], 1)
            with self.assertRaisesRegex(ValueError, "Direct scoring record"):
                evaluation.verify_scoring_provenance(output, protocol, switched_original, prepared_sha, {}, {})
            del switched["execution_gpu_override"]
            evaluation.save(stage / "protocol.json", switched)
            undeclared = switched_import | {"scoring_protocol_sha256": evaluation.sha256_file(stage / "protocol.json")}
            with self.assertRaisesRegex(ValueError, "override lacks a declaration"):
                evaluation.verify_scoring_provenance(output, protocol, undeclared, prepared_sha, {}, {})


if __name__ == "__main__":
    unittest.main()
