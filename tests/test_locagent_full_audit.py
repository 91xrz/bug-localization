"""Independent full LocAgent audits reject altered evidence and false completion."""
import ast
import importlib.util
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("full_locagent_audit", ROOT / "scripts/analysis/audit_locagent_full.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=True), encoding="utf-8")


class CaseAuditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        root = Path(self.temporary.name)
        self.run = root / "run"
        self.source = root / "snapshot/source"
        (self.source / "pkg").mkdir(parents=True)
        (self.source / "pkg/main.py").write_text("def foo():\n    return 1\n")
        (self.source / "pkg/broken.py").write_text("def invalid(:\n")
        (self.source / "pkg/non_utf8.py").write_bytes(b"\xff\xfe")
        self.record = {"instance_id": "example__repo-1", "repo": "example/repo",
                       "base_commit": "a" * 40, "problem_statement": "Original report",
                       "source_path": str(self.source), "dataset_row_index": 0}
        inventory = audit.source_inventory(self.source)
        write(self.source.parent / "snapshot.json", {"repository": "example/repo", "commit": "a" * 40, "files": inventory})
        self.case = self.run / "cases" / self.record["instance_id"]
        write(self.case / "input.json", self.record)
        graph = self.run / "indexes/graph/example__repo-1.pkl"
        graph.parent.mkdir(parents=True)
        # Deliberately not a valid pickle: a successful audit proves no unpickle.
        graph.write_bytes(b"graph bytes are hashed, not interpreted")
        write(self.case / "source_graph.json", {"instance_id": self.record["instance_id"],
            "base_commit": self.record["base_commit"], "source_path": str(self.source),
            "source_inventory_sha256": audit.digest(inventory), "source_files": len(inventory),
            "graph_sha256": audit.sha256(graph), "graph_nodes": 4, "graph_edges": 1,
            "node_types": {"directory": 1, "file": 2, "function": 1}})
        self.config = {"num_samples": 2, "max_steps": 20, "temperature": 1.0,
                       "max_context_tokens": 32768, "max_new_tokens": 2048, "seed": 42}
        self.protocol = {"tools": [{"type": "function", "function": {"name": "finish", "description": "Finish"}}],
                         "system": "System", "suffix": "You have access to the following functions:\n{description}",
                         "task": "Locate in {package_name}\n", "problem": "{title}\n{description}\n",
                         "reminder": "Continue", "stop": ["</function>"]}
        for index in (0, 1):
            folder = self.case / f"sample_{index:02d}"
            messages = audit._smoke.initial_messages(self.record, self.protocol)
            payload = {"model": "test", "messages": audit._smoke.wire_messages(messages, self.protocol),
                       "temperature": 1.0, "top_p": .8, "top_k": 0, "min_p": 0,
                       "repeat_penalty": 1.05, "repeat_last_n": 32768,
                       "seed": 43 + 100 * index, "stop": self.protocol["stop"],
                       "max_tokens": 2048, "stream": False, "cache_prompt": True}
            raw = "pkg/main.py\n<finish></finish>"
            response = {"id": "test", "model": "test", "usage": {"completion_tokens": 10},
                        "choices": [{"finish_reason": "stop", "message": {"content": raw}}]}
            write(folder / "call_001.json", {"status": "ok", "payload": payload,
                "request_sha256": audit.digest(payload), "server_response": response,
                "response_sha256": audit.digest(response), "input_tokens": 30,
                "rendered_prompt_sha256": "a" * 64})
            write(folder / "trajectory.json", {"status": "ok", "sample": index, "steps": 1,
                "tools": self.protocol["tools"], "tool_calls": [], "final_output": "pkg/main.py",
                "messages": messages + [{"role": "assistant", "content": raw}]})
        self.prediction = {"instance_id": self.record["instance_id"], "base_commit": self.record["base_commit"],
            "status": "ok", "ranked_files": ["pkg/main.py"], "ranked_modules": [], "ranked_entities": [],
            "successful_trajectories": 2, "valid_trajectories": 2,
            "tool_calls": 0, "tool_errors": 0, "parse_errors": 0}
        write(self.case / "prediction.json", self.prediction)

    def check(self):
        return audit.audit_case(self.run, self.record, self.prediction, self.config, "test", self.protocol)

    def test_real_file_inventory_keeps_syntax_error_and_excludes_bad_utf8(self):
        result = self.check()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["graph_files"], 2)
        self.assertEqual(result["verified_ranked_files"], ["pkg/main.py"])
        self.assertIn("indexes/graph/example__repo-1.pkl", result["artifacts_sha256"])
        self.assertNotIn("cases/example__repo-1/audit.json", result["artifacts_sha256"])

    def add_graph_files(self, *names):
        for name in names:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("value = 1\n", encoding="utf-8")
        inventory = audit.source_inventory(self.source)
        write(self.source.parent / "snapshot.json", {
            "repository": self.record["repo"], "commit": self.record["base_commit"], "files": inventory})
        proof = audit.read_json(self.case / "source_graph.json")
        graph_files = audit.graph_file_inventory(self.source, inventory)
        proof.update(source_inventory_sha256=audit.digest(inventory), source_files=len(inventory),
                     graph_files=graph_files)
        proof["node_types"]["file"] = len(graph_files)
        proof["graph_nodes"] = sum(proof["node_types"].values())
        write(self.case / "source_graph.json", proof)

    def set_final_output(self, index, output):
        folder = self.case / f"sample_{index:02d}"
        raw = output + "\n<finish></finish>"
        call = audit.read_json(folder / "call_001.json")
        call["server_response"]["choices"][0]["message"]["content"] = raw
        call["response_sha256"] = audit.digest(call["server_response"])
        write(folder / "call_001.json", call)
        trajectory = audit.read_json(folder / "trajectory.json")
        trajectory["final_output"] = output
        trajectory["messages"][-1]["content"] = raw
        write(folder / "trajectory.json", trajectory)

    def test_test_paths_remain_in_graph_but_not_repeated_output_rankings(self):
        self.add_graph_files("pkg/tests/test_main.py")
        self.set_final_output(0, "\n".join([
            "pkg/main.py", "pkg/tests/test_main.py", "pkg/main.py", "pkg/broken.py", "pkg/main.py"]))
        self.set_final_output(1, "\n".join([
            "pkg/tests/test_main.py", "pkg/main.py", "pkg/tests/test_main.py", "pkg/broken.py", "pkg/main.py"]))
        self.prediction["ranked_files"] = ["pkg/main.py", "pkg/broken.py"]
        write(self.case / "prediction.json", self.prediction)
        result = self.check()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["graph_files"], 3)
        self.assertEqual(result["verified_ranked_files"], ["pkg/main.py", "pkg/broken.py"])
        for sample in result["samples"]:
            self.assertEqual(sample["parsed_files"], ["pkg/main.py", "pkg/broken.py"])
        self.assertIn("pkg/tests/test_main.py", audit.read_json(self.case / "source_graph.json")["graph_files"])

    def test_excluding_tests_from_graph_coverage_is_rejected(self):
        self.add_graph_files("pkg/tests/test_main.py")
        proof = audit.read_json(self.case / "source_graph.json")
        proof["node_types"]["file"] -= 1
        proof["graph_nodes"] -= 1
        proof["graph_files"].remove("pkg/tests/test_main.py")
        write(self.case / "source_graph.json", proof)
        with self.assertRaisesRegex(ValueError, "graph file coverage"):
            self.check()

    def test_only_test_paths_make_finished_trajectories_invalid(self):
        self.add_graph_files("pkg/tests/test_main.py")
        for index in (0, 1):
            self.set_final_output(index, "pkg/tests/test_main.py\nfunction: test_main")
        self.prediction.update(status="failed", ranked_files=[], valid_trajectories=0)
        write(self.case / "prediction.json", self.prediction)
        result = self.check()
        self.assertEqual(result["status"], "passed")
        self.assertEqual(result["prediction_status"], "failed")
        self.assertEqual(result["graph_files"], 3)
        self.assertEqual(result["verified_ranked_files"], [])
        self.assertTrue(all(sample["status"] == "ok" and sample["parsed_files"] == []
                            for sample in result["samples"]))

    def test_one_test_only_trajectory_preserves_partial_ranking_but_fails_case(self):
        self.add_graph_files("pkg/tests/test_main.py")
        self.set_final_output(0, "pkg/tests/test_main.py")
        self.prediction.update(status="failed", valid_trajectories=1)
        write(self.case / "prediction.json", self.prediction)
        result = self.check()
        self.assertEqual(result["prediction_status"], "failed")
        self.assertEqual(result["verified_ranked_files"], ["pkg/main.py"])
        self.assertEqual(result["samples"][0]["parsed_files"], [])
        self.assertEqual(result["samples"][1]["parsed_files"], ["pkg/main.py"])

    def test_prediction_cannot_include_test_paths_present_in_both_outputs(self):
        self.add_graph_files("pkg/tests/test_main.py")
        for index in (0, 1):
            self.set_final_output(index, "pkg/main.py\npkg/tests/test_main.py")
        self.prediction["ranked_files"].append("pkg/tests/test_main.py")
        write(self.case / "prediction.json", self.prediction)
        with self.assertRaisesRegex(ValueError, "prediction.ranked_files"):
            self.check()

    def test_actual_snapshot_mutation_fails(self):
        (self.source / "pkg/main.py").write_text("changed source")
        with self.assertRaisesRegex(ValueError, "actual file hashes"):
            self.check()

    def test_graph_byte_mutation_fails_without_unpickling(self):
        graph = self.run / "indexes/graph/example__repo-1.pkl"
        graph.write_bytes(b"altered")
        with self.assertRaisesRegex(ValueError, "graph bytes"):
            self.check()

    def test_fused_prediction_change_fails(self):
        self.prediction["ranked_files"] = ["pkg/broken.py"]
        write(self.case / "prediction.json", self.prediction)
        with self.assertRaisesRegex(ValueError, "prediction.ranked_files"):
            self.check()

    def test_extra_wire_parameter_fails_even_with_recomputed_request_hash(self):
        path = self.case / "sample_00/call_001.json"
        call = audit.read_json(path)
        call["payload"]["tools"] = []
        call["request_sha256"] = audit.digest(call["payload"])
        write(path, call)
        with self.assertRaisesRegex(ValueError, "unexpected raw request fields"):
            self.check()

    def test_missing_second_sample_fails(self):
        (self.case / "sample_01").rename(self.case / "interrupted")
        with self.assertRaisesRegex(ValueError, "sample directories"):
            self.check()

    def test_surrogate_digest_and_legacy_trajectory_share_safe_encoding(self):
        self.assertEqual(len(audit.digest({"output": "\ud800"})), 64)
        self.assertEqual(audit.digest({"output": "\ud800"}), audit._smoke.digest({"output": "\ud800"}))

    def test_partial_never_claims_full_completion_or_exposes_full_metrics(self):
        result = self.check()
        write(self.case / "audit.json", result)
        terminal = {key: self.record[key] for key in ("instance_id", "base_commit", "dataset_row_index")}
        terminal.update(position=1, status="ok", identity_sha256="identity",
                        prediction_sha256=audit.sha256(self.case / "prediction.json"),
                        audit_sha256=audit.sha256(self.case / "audit.json"), elapsed_seconds=1)
        write(self.case / "terminal.json", terminal)
        write(self.run / "manifest.json", {"config": self.config, "model": {"model_alias": "test"}, "identity_sha256": "identity"})
        gold = [{"instance_id": self.record["instance_id"], "gold_files": ["pkg/main.py"]}]
        with patch.object(audit, "_audit_identity", return_value=self.protocol), \
             patch.object(audit, "audit_data", return_value=([self.record], gold, {})), \
             patch.object(audit, "audit_model", return_value={}):
            partial = audit.audit(self.run, partial=True)
            full = audit.audit(self.run)
        self.assertEqual(partial["status"], "passed")
        self.assertFalse(partial["full_run_complete"])
        self.assertEqual(partial["pending_instances"], 2293)
        self.assertNotIn("metrics", partial)
        self.assertNotIn("independent_evaluation", partial)
        self.assertEqual(full["status"], "failed")

    def test_tampered_terminal_audit_hash_fails(self):
        result = self.check()
        write(self.case / "audit.json", result)
        write(self.case / "terminal.json", {"instance_id": self.record["instance_id"],
            "base_commit": self.record["base_commit"], "dataset_row_index": 0, "position": 1,
            "status": "ok", "identity_sha256": "identity", "elapsed_seconds": 1,
            "prediction_sha256": audit.sha256(self.case / "prediction.json"), "audit_sha256": "0" * 64})
        write(self.run / "manifest.json", {"config": self.config, "model": {"model_alias": "test"}, "identity_sha256": "identity"})
        with patch.object(audit, "_audit_identity", return_value=self.protocol), \
             patch.object(audit, "audit_data", return_value=([self.record], [], {})), \
             patch.object(audit, "audit_model", return_value={}):
            result = audit.audit(self.run, partial=True)
        self.assertEqual(result["status"], "failed")
        self.assertIn("terminal.audit_sha256", result["errors"][0]["message"])


class LocalizationInventoryTests(unittest.TestCase):
    paths = {
        "pkg/main.py": True,
        "tests/main.py": False,
        "pkg/tests/main.py": False,
        "pkg/test_main.py": False,
        "pkg/TEST_main.py": False,
        "TeStS/main.py": False,
        "pkg/helpers_test.py": False,
        "pkg/helpers_testcases.py": False,
        "pkg/helpers TestCase.py": False,
        "pkg/teStdata/main.py": False,
        "pkg/contest.py": True,
        "pkg/latest.py": True,
        "pkg/conftest.py": True,
        "pkg/unittest.py": True,
        "pkg/helper-test.py": True,
        "pkg/.tests/main.py": True,
        "pkg/testament.py": False,
        "pkg/main.py:test_function": True,
    }

    def test_author_word_boundaries_and_order_are_preserved(self):
        paths = list(self.paths)
        expected = [path for path, included in self.paths.items() if included]
        self.assertEqual(audit.localization_file_inventory(paths), expected)
        self.assertEqual(audit.localization_file_inventory(paths[::-1]), expected[::-1])
        self.assertEqual(paths, list(self.paths))

    @unittest.skipUnless((ROOT / ".runtime/locagent/upstream/dependency_graph/traverse_graph.py").is_file(),
                         "Prepare the pinned LocAgent checkout for upstream parity")
    def test_filter_matches_original_author_function(self):
        source = ROOT / ".runtime/locagent/upstream/dependency_graph/traverse_graph.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        function = next(node for node in tree.body
                        if isinstance(node, ast.FunctionDef) and node.name == "is_test_file")
        namespace = {"re": re}
        # Compile only the pinned, pure author predicate: no dependency imports,
        # graph unpickling, or generated model/source code is executed.
        exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
        original = namespace["is_test_file"]
        for path, included in self.paths.items():
            with self.subTest(path=path):
                self.assertEqual(not original(path), included)
                self.assertEqual(audit.localization_file_inventory([path]), [path] if included else [])


if __name__ == "__main__":
    unittest.main()
