import unittest
from pathlib import Path

from bug_localization.genloc_ghrb import (
    JavaAuthorCode, JavaToolbox, build_java_file_data, parse_java_file,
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


if __name__ == "__main__":
    unittest.main()
