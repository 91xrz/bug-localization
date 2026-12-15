from contextlib import redirect_stdout
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from bug_localization.genloc_ghrb import (
    JavaAuthorCode, JavaToolbox, _exploration_messages, build_java_file_data, parse_java_file, run,
)


class GenLocGHRBJavaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.author = JavaAuthorCode(Path(".runtime/external-baselines/genloc-code"))

    def test_java_parser_and_five_author_tools(self):
        path = "src/main/java/org/example/Foo.java"
        documents = [{"file_path": path,
                      "content": "package org.example;\nclass Foo { int bar(String x) { return x.length(); } }",
                      "sha256": "source-hash"}]
        data, audit = build_java_file_data(documents)
        self.assertEqual(data[0]["methods"][0]["signature"], "bar(String x)")
        self.assertFalse(audit[0]["parse_error"])
        toolbox = JavaToolbox(data, [path], self.author)
        self.assertEqual(toolbox.execute("search_file", {"filename": "Foo"})[0]["filepath"], path)
        self.assertEqual(toolbox.execute("get_method_signatures_of_a_file", {"filepath": path})[
            "method signatures"], ["bar(String x)"])
        body = toolbox.execute("get_method_body", {"filepath": path,
                                                       "method_signature": "bar(String x)"})
        self.assertIn("return x.length()", body[0]["method body"])
        self.assertEqual(toolbox.execute("search_method", {"method_name": "bar"})[0]["filepath"], path)
        self.assertEqual(toolbox.execute("get_candidate_files", {}), [path])

    def test_malformed_java_is_retained_with_auditable_partial_parse(self):
        raw, root, errors = parse_java_file("class Broken { void f( {\n")
        self.assertTrue(root.has_error)
        self.assertTrue(errors)
        self.assertEqual(raw.decode(), "class Broken { void f( {\n")

    def test_java_author_assets_are_pinned(self):
        self.assertEqual(self.author.iteration_policy["forced_final_iteration_index"], 8)
        descriptions = [tool["function"]["description"] for tool in self.author.tools
                        if "description" in tool["function"]]
        self.assertTrue(any("Java" in description for description in descriptions))
        self.assertFalse(any("Python" in description for description in descriptions))

    def test_transport_example_does_not_rewrite_user_report(self):
        report = "Running exact/repository/path.py generates Foo.java incorrectly"
        messages = _exploration_messages(report, self.author)
        self.assertIn("exact/repository/Path.java", messages[0]["content"])
        self.assertIn(report, messages[-1]["content"])

    def test_each_terminal_is_distinct_and_resume_skips_it(self):
        project = Path(__file__).resolve().parents[1]
        config = json.loads((project / "configs/experiments/genloc_ghrb_20261214.json").read_text())
        selection = json.loads((project / config["smoke_selection_manifest"]).read_text())
        samples = [{"identity": item, "report": {"repo_name": item["repository"],
                    "issue_id": item["issue_id"], "before_fix_sha": item["before_fix_sha"]}}
                   for item in selection["samples"]]
        path = "src/Foo.java"
        docs = [{"file_path": path, "sha256": "hash", "content": "class Foo {}"}]
        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch("bug_localization.genloc_ghrb.select_samples", return_value=(samples, selection)),
              patch("bug_localization.genloc_ghrb.prepare_report", return_value=(None, [path], "query")),
              patch("bug_localization.genloc_ghrb.get_snapshot", return_value=(None, None)),
              patch("bug_localization.genloc_ghrb.collect_files", return_value=(docs, [])),
              patch("bug_localization.genloc_runtime.LocalToolGenerator") as generator,
              patch("bug_localization.genloc_embedding.CodeXEmbed") as embedder,
              patch("bug_localization.genloc_ghrb.localize_java") as localize):
            generator.return_value.identity = embedder.return_value.identity = {}
            generator.return_value.calls = 1
            localize.side_effect = lambda *a: {"ranking": [path], "initial_ranking": [path],
                                               "query_truncated": False}
            folder, first = run(project, config, tmp, smoke=True)
            _, resumed = run(project, config, tmp, smoke=True)
            self.assertEqual(first, resumed)
            self.assertEqual(localize.call_count, 3)
            terminal = [json.loads(p.read_text()) for p in sorted((folder / "cases").glob("*/record.json"))]
            self.assertEqual([r["dataset_row"] for r in terminal], [113, 126, 0])
            self.assertEqual(json.loads((folder / "progress.json").read_text())["status"], "completed")


if __name__ == "__main__":
    unittest.main()
