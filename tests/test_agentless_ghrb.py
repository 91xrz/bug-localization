import unittest
from pathlib import Path

from bug_localization.agentless_ghrb import (
    JavaAuthorCode, build_java_structure, filter_java_irrelevant_response,
    make_java_messages, parse_java_file_response,
)


class AgentlessGHRBJavaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.author = JavaAuthorCode(Path(".runtime/external-baselines/agentless-code"))

    def test_java_structure_and_prompts(self):
        path = "src/main/java/org/example/Foo.java"
        docs = [{"file_path": path,
                 "content": "package org.example;\nclass Foo { int bar(String x) { return x.length(); } }",
                 "sha256": "source-hash"}]
        structure, audits = build_java_structure(docs, self.author)
        self.assertEqual(structure["src"]["main"]["java"]["org"]["example"]["Foo.java"][
            "classes"][0]["name"], "Foo")
        self.assertEqual(audits[0]["method_count"], 1)
        messages = self.author
        self.assertNotIn(".py", messages.file_prompt + messages.irrelevant_prompt + messages.system_prompt)
        self.assertIn(".java", messages.file_prompt)
        self.assertIn("Foo.java", self.author.show_project_structure(structure))

    def test_author_file_ranking_and_irrelevant_filter_use_java_suffix(self):
        paths = ["src/main/java/Foo.java", "src/test/java/FooTest.java"]
        ranking, audit = parse_java_file_response(paths[0] + "\n" + paths[0], paths)
        self.assertEqual(ranking, [paths[0]])
        self.assertEqual(audit["duplicate_paths"], [paths[0]])
        retained, audit = filter_java_irrelevant_response("src/test/java/", paths)
        self.assertEqual(retained, [paths[0]])
        self.assertEqual(audit["removed_files"], [paths[1]])

    def test_nested_types_constructor_and_malformed_java(self):
        raw = ("class Foo { Foo() {} interface Inner { String title(); } void print() {} }\n"
               "record Item(String name) { Item { name = name.trim(); } }")
        classes, _, lines, errors = self.author.parse_java_file(raw)
        self.assertFalse(errors)
        self.assertEqual(lines, raw.splitlines())
        self.assertEqual({c["name"]: [m["name"] for m in c["methods"]] for c in classes},
                         {"Foo": ["Foo", "print"], "Inner": ["title"], "Item": ["Item"]})
        broken = "class Broken { void test( {"
        _, _, lines, errors = self.author.parse_java_file(broken)
        self.assertEqual(lines, [broken])
        self.assertTrue(errors)

    def test_java_leaf_under_dotted_folder_and_literal_report(self):
        docs = [{"file_path": "org.test/Foo.java", "content": "// source only"}]
        tree, audit = build_java_structure(docs, self.author)
        self.assertEqual(audit[0]["class_count"], 0)
        self.assertEqual(self.author.show_project_structure(tree), "org.test/\n    Foo.java\n")
        report = "Python generator.py fails to generate Foo.java"
        for stage in ("files", "irrelevant"):
            messages = make_java_messages(report, tree, self.author, stage=stage)
            self.assertIn(report, messages[-1]["content"])
        with self.assertRaises(ValueError):
            build_java_structure(docs + docs, self.author)

    def test_exact_match_and_literal_prefixes_only(self):
        paths = ["src/A.java", "src/AB.java", "test/A.java"]
        ranked, audit = parse_java_file_response("unknown.java\nsrc/A.java\n src/AB.java\ntest/A.java", paths)
        self.assertEqual(ranked, [paths[0], paths[2]])
        self.assertEqual(audit["invalid_lines"], ["unknown.java", " src/AB.java"])
        kept, _ = filter_java_irrelevant_response("src/A.java\ntest/\nsrc/AB.py", paths)
        self.assertEqual(kept, ["src/AB.java"])


if __name__ == "__main__":
    unittest.main()
