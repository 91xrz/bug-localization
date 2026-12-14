import unittest
from pathlib import Path

from bug_localization.agentless_ghrb import (
    JavaAuthorCode, build_java_structure, filter_java_irrelevant_response,
    parse_java_file_response,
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


if __name__ == "__main__":
    unittest.main()
